"""
Pure-PyTorch Sparse 3D Convolution backend (`SPARSE_BACKEND='pytorch'`) for Native Windows (CUDA & CPU).

Provides a zero-compile drop-in replacement for `spconv.pytorch` (`SubMConv3d`, `SparseConv3d`,
`SparseInverseConv3d`, and `SparseConvTensor`) with exact weight layout compatibility
`(out_channels, kD, kH, kW, in_channels)` for `dotblue/GenSfm` / TRELLIS checkpoints.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import DEBUG, SparseTensor

_CHUNK_ROWS = 65536
_RULEBOOK_CACHE_MAX_POINTS = 120000


def _to_3tuple(val: Union[int, Sequence[int]]) -> Tuple[int, int, int]:
    if isinstance(val, int):
        return (val, val, val)
    if len(val) == 3:
        return (int(val[0]), int(val[1]), int(val[2]))
    raise ValueError(f"Expected int or 3-tuple, got {val}")


def _pack_coords_int64(coords: torch.Tensor) -> torch.Tensor:
    """
    Pack (batch, x, y, z) coordinates into unique int64 keys.
    Supports batch up to 32767 and spatial coordinates in [0, 65535].
    """
    c = coords.to(torch.int64)
    return (c[:, 0] << 48) | (c[:, 1] << 32) | (c[:, 2] << 16) | c[:, 3]


class PyTorchSparseData:
    """
    Pure-PyTorch container mirroring `spconv.pytorch.SparseConvTensor`.
    """

    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape: Sequence[int],
        batch_size: int,
        indice_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._features = features
        self.indices = indices.to(torch.int32).contiguous()
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.indice_dict: Dict[str, Any] = {} if indice_dict is None else indice_dict

    @property
    def features(self) -> torch.Tensor:
        return self._features

    @features.setter
    def features(self, value: torch.Tensor) -> None:
        self._features = value

    def replace_feature(self, new_features: torch.Tensor) -> "PyTorchSparseData":
        return PyTorchSparseData(
            features=new_features,
            indices=self.indices,
            spatial_shape=self.spatial_shape,
            batch_size=self.batch_size,
            indice_dict=self.indice_dict,
        )

    def dense(self, channels_first: bool = True) -> torch.Tensor:
        feats = self._features
        coords = self.indices.long()
        d, h, w = self.spatial_shape
        c_shape = feats.shape[1:]
        out = torch.zeros(
            (self.batch_size, d, h, w, *c_shape),
            dtype=feats.dtype,
            device=feats.device,
        )
        if coords.shape[0] > 0:
            out[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]] = feats
        if channels_first:
            # Move channels right after batch: (B, *C, D, H, W)
            perm = [0] + list(range(4, 4 + len(c_shape))) + [1, 2, 3]
            out = out.permute(*perm).contiguous()
        return out


def _get_sorted_index(data: PyTorchSparseData, indice_key: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (sorted_keys, sort_perm) cached on `data.indice_dict`."""
    cache_tag = f"__sort_{indice_key or id(data.indices)}"
    cached = data.indice_dict.get(cache_tag)
    if cached is not None:
        sorted_keys, sort_perm, cached_n, cached_dev = cached
        if cached_n == data.indices.shape[0] and cached_dev == data.indices.device:
            return sorted_keys, sort_perm

    keys = _pack_coords_int64(data.indices)
    sorted_keys, sort_perm = torch.sort(keys)
    data.indice_dict[cache_tag] = (sorted_keys, sort_perm, data.indices.shape[0], data.indices.device)
    return sorted_keys, sort_perm


def _find_subm_pairs_for_offset(
    coords: torch.Tensor,
    sorted_keys: torch.Tensor,
    sort_perm: torch.Tensor,
    od: int,
    oh: int,
    ow: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Find (src_idx, dst_idx) pairs such that coords[src_idx] == coords[dst_idx] + (0, od, oh, ow).
    """
    n_pts = coords.shape[0]
    if n_pts == 0:
        empty = torch.empty((0,), dtype=torch.long, device=coords.device)
        return empty, empty

    b = coords[:, 0]
    nx = coords[:, 1] + od
    ny = coords[:, 2] + oh
    nz = coords[:, 3] + ow

    valid = (nx >= 0) & (ny >= 0) & (nz >= 0) & (nx < 65536) & (ny < 65536) & (nz < 65536)
    valid_dst = torch.nonzero(valid, as_tuple=False).flatten()
    if valid_dst.numel() == 0:
        empty = torch.empty((0,), dtype=torch.long, device=coords.device)
        return empty, empty

    nb_keys = (
        (b[valid_dst].to(torch.int64) << 48)
        | (nx[valid_dst].to(torch.int64) << 32)
        | (ny[valid_dst].to(torch.int64) << 16)
        | nz[valid_dst].to(torch.int64)
    )
    pos = torch.searchsorted(sorted_keys, nb_keys)
    pos_clamped = pos.clamp(max=n_pts - 1)
    hit = sorted_keys[pos_clamped] == nb_keys

    dst_idx = valid_dst[hit]
    src_idx = sort_perm[pos_clamped[hit]]
    return src_idx, dst_idx


class _PyTorchSubMConv3dImpl(nn.Module):
    """
    Submanifold 3D convolution matching `spconv.pytorch.SubMConv3d` parameter names & shapes:
      - weight: (out_channels, kD, kH, kW, in_channels)
      - bias:   (out_channels,) or None
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Sequence[int]],
        dilation: Union[int, Sequence[int]] = 1,
        bias: bool = True,
        indice_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _to_3tuple(kernel_size)
        self.stride = (1, 1, 1)
        self.dilation = _to_3tuple(dilation)
        self.padding = tuple(k // 2 for k in self.kernel_size)
        self.indice_key = indice_key
        self.subm = True
        self.inverse = False
        self.transposed = False
        self.groups = 1

        kd, kh, kw = self.kernel_size
        self.weight = nn.Parameter(torch.empty((self.out_channels, kd, kh, kw, self.in_channels)))
        if bias:
            self.bias = nn.Parameter(torch.empty((self.out_channels,)))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        n = self.in_channels * self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2]
        stdv = 1.0 / math.sqrt(max(n, 1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, data: PyTorchSparseData) -> PyTorchSparseData:
        feats = data.features
        coords = data.indices
        n_pts = feats.shape[0]
        kd, kh, kw = self.kernel_size
        dd, dh, dw = self.dilation

        # Fast path: 1x1x1 pointwise sparse convolution
        if kd == 1 and kh == 1 and kw == 1:
            w_2d = self.weight.reshape(self.out_channels, self.in_channels).to(feats.dtype)
            b_1d = self.bias.to(feats.dtype) if self.bias is not None else None
            if n_pts <= _CHUNK_ROWS:
                out = F.linear(feats, w_2d, b_1d)
            else:
                out = torch.empty((n_pts, self.out_channels), dtype=feats.dtype, device=feats.device)
                for s0 in range(0, n_pts, _CHUNK_ROWS):
                    out[s0 : s0 + _CHUNK_ROWS] = F.linear(feats[s0 : s0 + _CHUNK_ROWS], w_2d, b_1d)
            return data.replace_feature(out)

        out = torch.zeros((n_pts, self.out_channels), dtype=feats.dtype, device=feats.device)
        if n_pts == 0:
            return data.replace_feature(out)

        if self.bias is not None:
            out.add_(self.bias.to(feats.dtype).unsqueeze(0))

        # Use cached rulebook when voxel count is moderate (e.g., Stage 2 64^3 denoising runs 25x)
        rulebook_key = (
            f"__subm_rb_{self.indice_key}_{self.kernel_size}_{self.dilation}"
            if self.indice_key is not None and n_pts <= _RULEBOOK_CACHE_MAX_POINTS
            else None
        )
        cached_rb: Optional[Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]]] = None
        if rulebook_key is not None:
            rb_entry = data.indice_dict.get(rulebook_key)
            if rb_entry is not None and rb_entry[0] == n_pts and rb_entry[1] == coords.device:
                cached_rb = rb_entry[2]
            else:
                cached_rb = {}
                data.indice_dict[rulebook_key] = (n_pts, coords.device, cached_rb)

        sorted_keys, sort_perm = _get_sorted_index(data, self.indice_key)
        hd, hh, hw = kd // 2, kh // 2, kw // 2

        for id_k in range(kd):
            od = (id_k - hd) * dd
            for ih_k in range(kh):
                oh = (ih_k - hh) * dh
                for iw_k in range(kw):
                    ow = (iw_k - hw) * dw
                    w_slice = self.weight[:, id_k, ih_k, iw_k, :].to(feats.dtype)

                    if od == 0 and oh == 0 and ow == 0:
                        if n_pts <= _CHUNK_ROWS:
                            out.add_(F.linear(feats, w_slice))
                        else:
                            for s0 in range(0, n_pts, _CHUNK_ROWS):
                                out[s0 : s0 + _CHUNK_ROWS].add_(F.linear(feats[s0 : s0 + _CHUNK_ROWS], w_slice))
                        continue

                    offset_tuple = (od, oh, ow)
                    if cached_rb is not None and offset_tuple in cached_rb:
                        src_idx, dst_idx = cached_rb[offset_tuple]
                    else:
                        src_idx, dst_idx = _find_subm_pairs_for_offset(coords, sorted_keys, sort_perm, od, oh, ow)
                        if cached_rb is not None:
                            cached_rb[offset_tuple] = (src_idx, dst_idx)

                    m = src_idx.numel()
                    if m == 0:
                        continue

                    if m <= _CHUNK_ROWS:
                        out.index_add_(0, dst_idx, F.linear(feats[src_idx], w_slice))
                    else:
                        for s0 in range(0, m, _CHUNK_ROWS):
                            s_blk = src_idx[s0 : s0 + _CHUNK_ROWS]
                            d_blk = dst_idx[s0 : s0 + _CHUNK_ROWS]
                            out.index_add_(0, d_blk, F.linear(feats[s_blk], w_slice))

        return data.replace_feature(out)


class _PyTorchStridedSparseConv3dImpl(nn.Module):
    """
    General strided/padded Sparse 3D convolution matching `spconv.pytorch.SparseConv3d`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]] = 1,
        padding: Optional[Union[int, Sequence[int]]] = 0,
        dilation: Union[int, Sequence[int]] = 1,
        bias: bool = True,
        indice_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _to_3tuple(kernel_size)
        self.stride = _to_3tuple(stride)
        self.padding = _to_3tuple(0 if padding is None else padding)
        self.dilation = _to_3tuple(dilation)
        self.indice_key = indice_key
        self.subm = False
        self.inverse = False
        self.transposed = False
        self.groups = 1

        kd, kh, kw = self.kernel_size
        self.weight = nn.Parameter(torch.empty((self.out_channels, kd, kh, kw, self.in_channels)))
        if bias:
            self.bias = nn.Parameter(torch.empty((self.out_channels,)))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        n = self.in_channels * self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2]
        stdv = 1.0 / math.sqrt(max(n, 1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, data: PyTorchSparseData) -> PyTorchSparseData:
        feats = data.features
        coords = data.indices
        kd, kh, kw = self.kernel_size
        sd, sh, sw = self.stride
        pd, ph, pw = self.padding
        dd, dh, dw = self.dilation

        out_spatial = [
            (data.spatial_shape[i] + 2 * self.padding[i] - self.dilation[i] * (self.kernel_size[i] - 1) - 1)
            // self.stride[i]
            + 1
            for i in range(3)
        ]

        # Collect all output coordinates reached by each active input voxel
        all_out_keys: List[torch.Tensor] = []
        pair_records: List[Tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
        b = coords[:, 0].to(torch.int64)
        ix, iy, iz = coords[:, 1].to(torch.int64), coords[:, 2].to(torch.int64), coords[:, 3].to(torch.int64)

        for id_k in range(kd):
            num_x = ix + pd - id_k * dd
            vx = (num_x >= 0) & ((num_x % sd) == 0)
            ox = num_x // sd
            vx &= ox < out_spatial[0]
            for ih_k in range(kh):
                num_y = iy + ph - ih_k * dh
                vy = vx & (num_y >= 0) & ((num_y % sh) == 0)
                oy = num_y // sh
                vy &= oy < out_spatial[1]
                for iw_k in range(kw):
                    num_z = iz + pw - iw_k * dw
                    vz = vy & (num_z >= 0) & ((num_z % sw) == 0)
                    oz = num_z // sw
                    vz &= oz < out_spatial[2]
                    src_idx = torch.nonzero(vz, as_tuple=False).flatten()
                    if src_idx.numel() == 0:
                        continue
                    out_keys = (b[src_idx] << 48) | (ox[src_idx] << 32) | (oy[src_idx] << 16) | oz[src_idx]
                    all_out_keys.append(out_keys)
                    pair_records.append((id_k, ih_k, iw_k, src_idx, out_keys))

        if not all_out_keys:
            empty_feats = torch.empty((0, self.out_channels), dtype=feats.dtype, device=feats.device)
            empty_coords = torch.empty((0, 4), dtype=torch.int32, device=coords.device)
            return PyTorchSparseData(empty_feats, empty_coords, out_spatial, data.batch_size)

        unique_keys = torch.unique(torch.cat(all_out_keys, dim=0), sorted=True)
        n_out = unique_keys.shape[0]
        out_coords = torch.stack(
            [
                (unique_keys >> 48) & 0xFFFF,
                (unique_keys >> 32) & 0xFFFF,
                (unique_keys >> 16) & 0xFFFF,
                unique_keys & 0xFFFF,
            ],
            dim=-1,
        ).to(torch.int32)

        out_feats = torch.zeros((n_out, self.out_channels), dtype=feats.dtype, device=feats.device)
        if self.bias is not None:
            out_feats.add_(self.bias.to(feats.dtype).unsqueeze(0))

        inv_records: List[Tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
        for id_k, ih_k, iw_k, src_idx, out_keys in pair_records:
            dst_idx = torch.searchsorted(unique_keys, out_keys)
            w_slice = self.weight[:, id_k, ih_k, iw_k, :].to(feats.dtype)
            out_feats.index_add_(0, dst_idx, F.linear(feats[src_idx], w_slice))
            if self.indice_key is not None:
                inv_records.append((id_k, ih_k, iw_k, src_idx, dst_idx))

        new_indice_dict = dict(data.indice_dict)
        if self.indice_key is not None:
            new_indice_dict[f"__inv_{self.indice_key}"] = {
                "in_indices": coords,
                "in_spatial_shape": list(data.spatial_shape),
                "pairs": inv_records,
            }
        return PyTorchSparseData(out_feats, out_coords, out_spatial, data.batch_size, indice_dict=new_indice_dict)


class _PyTorchInverseConv3dImpl(nn.Module):
    """Inverse sparse convolution paired with `_PyTorchStridedSparseConv3dImpl` via `indice_key`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Sequence[int]],
        bias: bool = True,
        indice_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _to_3tuple(kernel_size)
        self.indice_key = indice_key
        kd, kh, kw = self.kernel_size
        self.weight = nn.Parameter(torch.empty((self.out_channels, kd, kh, kw, self.in_channels)))
        if bias:
            self.bias = nn.Parameter(torch.empty((self.out_channels,)))
        else:
            self.register_parameter("bias", None)
        n = self.in_channels * kd * kh * kw
        stdv = 1.0 / math.sqrt(max(n, 1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, data: PyTorchSparseData) -> PyTorchSparseData:
        inv_entry = data.indice_dict.get(f"__inv_{self.indice_key}")
        if inv_entry is None:
            raise RuntimeError(
                f"Inverse sparse conv cache missing for indice_key='{self.indice_key}'."
            )
        in_indices = inv_entry["in_indices"]
        in_spatial_shape = inv_entry["in_spatial_shape"]
        pairs = inv_entry["pairs"]

        feats = data.features
        out_feats = torch.zeros((in_indices.shape[0], self.out_channels), dtype=feats.dtype, device=feats.device)
        if self.bias is not None:
            out_feats.add_(self.bias.to(feats.dtype).unsqueeze(0))

        for id_k, ih_k, iw_k, orig_src_idx, orig_dst_idx in pairs:
            w_slice = self.weight[:, id_k, ih_k, iw_k, :].to(feats.dtype)
            out_feats.index_add_(0, orig_src_idx, F.linear(feats[orig_dst_idx], w_slice))

        return PyTorchSparseData(
            out_feats,
            in_indices,
            in_spatial_shape,
            data.batch_size,
            indice_dict=data.indice_dict,
        )


class SparseConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]] = 1,
        dilation: Union[int, Sequence[int]] = 1,
        padding: Optional[Union[int, Sequence[int]]] = None,
        bias: bool = True,
        indice_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        stride_t = _to_3tuple(stride)
        if stride_t == (1, 1, 1) and padding is None:
            self.conv: nn.Module = _PyTorchSubMConv3dImpl(
                in_channels,
                out_channels,
                kernel_size,
                dilation=dilation,
                bias=bias,
                indice_key=indice_key,
            )
        else:
            self.conv = _PyTorchStridedSparseConv3dImpl(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride_t,
                padding=padding,
                dilation=dilation,
                bias=bias,
                indice_key=indice_key,
            )
        self.stride = stride_t
        self.padding = padding

    def forward(self, x: SparseTensor) -> SparseTensor:
        spatial_changed = any(s != 1 for s in self.stride) or (self.padding is not None)
        new_data = self.conv(x.data)
        new_shape = [x.shape[0], self.conv.out_channels]
        new_layout = None if spatial_changed else x.layout

        if spatial_changed and (x.shape[0] != 1):
            fwd = new_data.indices[:, 0].argsort()
            bwd = torch.zeros_like(fwd).scatter_(0, fwd, torch.arange(fwd.shape[0], device=fwd.device))
            sorted_feats = new_data.features[fwd]
            sorted_coords = new_data.indices[fwd]
            unsorted_data = new_data
            new_data = PyTorchSparseData(
                sorted_feats,
                sorted_coords,
                unsorted_data.spatial_shape,
                unsorted_data.batch_size,
                indice_dict=unsorted_data.indice_dict,
            )

        out = SparseTensor(
            new_data,
            shape=torch.Size(new_shape),
            layout=new_layout,
            scale=tuple(s * st for s, st in zip(x._scale, self.stride)),
            spatial_cache=x._spatial_cache,
        )

        if spatial_changed and (x.shape[0] != 1):
            out.register_spatial_cache(f"conv_{self.stride}_unsorted_data", unsorted_data)
            out.register_spatial_cache(f"conv_{self.stride}_sort_bwd", bwd)
        return out


class SparseInverseConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]] = 1,
        dilation: Union[int, Sequence[int]] = 1,
        bias: bool = True,
        indice_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.conv = _PyTorchInverseConv3dImpl(
            in_channels,
            out_channels,
            kernel_size,
            bias=bias,
            indice_key=indice_key,
        )
        self.stride = _to_3tuple(stride)

    def forward(self, x: SparseTensor) -> SparseTensor:
        spatial_changed = any(s != 1 for s in self.stride)
        if spatial_changed:
            data = x.get_spatial_cache(f"conv_{self.stride}_unsorted_data")
            bwd = x.get_spatial_cache(f"conv_{self.stride}_sort_bwd")
            data = data.replace_feature(x.feats[bwd])
            if DEBUG:
                assert torch.equal(data.indices, x.coords[bwd]), "Recover the original order failed"
        else:
            data = x.data

        new_data = self.conv(data)
        new_shape = [x.shape[0], self.conv.out_channels]
        new_layout = None if spatial_changed else x.layout
        return SparseTensor(
            new_data,
            shape=torch.Size(new_shape),
            layout=new_layout,
            scale=tuple(s // st for s, st in zip(x._scale, self.stride)),
            spatial_cache=x._spatial_cache,
        )
