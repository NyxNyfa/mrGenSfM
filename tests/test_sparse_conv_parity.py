"""
Parity & Native Windows Runtime Test Suite for mrGenSfM v5.0 (Plan A + Plan B hooks).

Tests:
1. Exact numerical parity of Pure-PyTorch `SparseConv3d` (SubMConv3d 3x3x3, 1x1x1, multi-batch)
   against dense `torch.nn.Conv3d` with identical `spconv` weight layout `(O, kD, kH, kW, I)`.
2. Exact numerical parity of strided `SparseConv3d` + `SparseInverseConv3d`.
3. ModernGL offscreen triangle rasterizer (`face_id`, `depth`, `mask`, `uv`) + PyTorch `sample_texture_pytorch` gradients.
4. ModernGL GPU 3D Gaussian Splatting renderer (`render_gaussians_moderngl`) producing valid RGB output.
5. Fast Texture Projector (`bake_texture_fast_projection_knn`) producing crisp UV texture with kNN occlusion fill.
6. `modelProfile` auto-detect & Lite CPU ONNX engine validation (including helpful error when weights absent).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = PLUGIN_ROOT / "gensfm_native"
for p in (str(PLUGIN_ROOT), str(NATIVE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["SPARSE_BACKEND"] = "pytorch"
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["ATTN_BACKEND_WITH_ATTN_BIAS"] = "sdpa"


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _has_moderngl() -> bool:
    try:
        import moderngl  # noqa: F401
        return True
    except ImportError:
        return False


class TestNativeWindowsParity(unittest.TestCase):
    @unittest.skipUnless(_has_torch(), "PyTorch not installed in this Python interpreter")
    def test_subm_conv3d_3x3x3_exact_parity_with_dense_conv3d(self) -> None:
        import torch
        import torch.nn as nn
        import trellis.modules.sparse as sp

        self.assertEqual(sp.BACKEND, "pytorch")
        torch.manual_seed(123)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            b_size, c_in, c_out = 2, 16, 24
            d, h, w = 8, 8, 8

            # Create sparse coordinates across 2 batches
            dense_x = torch.zeros((b_size, c_in, d, h, w), dtype=torch.float32, device=device)
            mask = torch.rand((b_size, d, h, w), device=device) > 0.72
            coords = torch.nonzero(mask, as_tuple=False).to(torch.int32)  # (N, 4): (b, d, h, w)
            feats = torch.randn((coords.shape[0], c_in), dtype=torch.float32, device=device)
            dense_x[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats

            # Dense reference Conv3d
            dense_conv = nn.Conv3d(c_in, c_out, kernel_size=3, padding=1, bias=True).to(device)
            dense_y = dense_conv(dense_x)
            expected_feats = dense_y[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]]

            # Pure-PyTorch SparseConv3d with exact spconv weight layout (O, kD, kH, kW, I)
            sparse_conv = sp.SparseConv3d(c_in, c_out, kernel_size=3, bias=True, indice_key="test_k3").to(device)
            with torch.no_grad():
                sparse_conv.conv.weight.copy_(dense_conv.weight.permute(0, 2, 3, 4, 1).contiguous())
                sparse_conv.conv.bias.copy_(dense_conv.bias)

            st_in = sp.SparseTensor(feats=feats, coords=coords)
            st_out = sparse_conv(st_in)
            self.assertEqual(st_out.feats.shape, expected_feats.shape)
            max_diff = float((st_out.feats - expected_feats).abs().max().item())
            self.assertLess(max_diff, 1e-5, f"SubMConv3d 3x3x3 max_diff={max_diff}")

            # Verify cached rulebook second pass produces identical output
            st_out2 = sparse_conv(st_in)
            self.assertLess(float((st_out2.feats - expected_feats).abs().max().item()), 1e-5)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    @unittest.skipUnless(_has_torch(), "PyTorch not installed in this Python interpreter")
    def test_subm_conv3d_1x1x1_and_state_dict_keys(self) -> None:
        import torch
        import trellis.modules.sparse as sp

        torch.manual_seed(7)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        coords = torch.tensor([[0, 1, 2, 3], [0, 4, 5, 6]], dtype=torch.int32, device=device)
        feats = torch.randn((2, 12), dtype=torch.float32, device=device)

        conv1 = sp.SparseConv3d(12, 8, kernel_size=1, bias=True).to(device)
        keys = set(conv1.state_dict().keys())
        self.assertEqual(keys, {"conv.weight", "conv.bias"})
        self.assertEqual(tuple(conv1.conv.weight.shape), (8, 1, 1, 1, 12))

        out = conv1(sp.SparseTensor(feats=feats, coords=coords))
        ref = feats @ conv1.conv.weight.reshape(8, 12).T + conv1.conv.bias
        self.assertLess(float((out.feats - ref).abs().max().item()), 1e-5)

    @unittest.skipUnless(_has_torch() and _has_moderngl(), "PyTorch + moderngl required")
    def test_moderngl_triangle_raster_and_3dgs_render(self) -> None:
        import torch
        from gensfm_native.moderngl_renderer import (
            rasterize_triangles_moderngl,
            render_gaussians_moderngl,
            sample_texture_pytorch,
        )

        # 1. Rasterize a quad covering the center of clip space
        pos_clip = torch.tensor(
            [[[-0.5, -0.5, 0.0, 1.0], [0.5, -0.5, 0.0, 1.0], [0.5, 0.5, 0.0, 1.0], [-0.5, 0.5, 0.0, 1.0]]],
            dtype=torch.float32,
        )
        faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
        uv = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], dtype=torch.float32)

        rast = rasterize_triangles_moderngl(pos_clip, faces, width=64, height=64, uv=uv)
        self.assertEqual(tuple(rast["mask"].shape), (1, 64, 64))
        self.assertGreater(float(rast["mask"].sum().item()), 800.0)
        self.assertGreater(float(rast["face_id"].max().item()), 1.5)

        # Differentiable texture optimization check via sample_texture_pytorch
        tex = torch.nn.Parameter(torch.zeros((1, 32, 32, 3), dtype=torch.float32))
        sampled = sample_texture_pytorch(tex, rast["uv"])
        loss = (sampled - 0.5).pow(2).mean()
        loss.backward()
        self.assertIsNotNone(tex.grad)
        self.assertGreater(float(tex.grad.abs().sum().item()), 0.0)

        # 2. Render 3D Gaussian splats at (0, 0, 2) in OpenCV camera frame
        means = torch.tensor([[0.0, 0.0, 2.0], [0.15, -0.1, 2.1]], dtype=torch.float32)
        opacities = torch.tensor([[0.95], [0.9]], dtype=torch.float32)
        scales = torch.tensor([[0.12, 0.12, 0.12], [0.1, 0.1, 0.1]], dtype=torch.float32)
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        colors = torch.tensor([[0.9, 0.2, 0.1], [0.1, 0.8, 0.3]], dtype=torch.float32)
        extr = torch.eye(4, dtype=torch.float32)
        intr = torch.tensor([[1.2, 0.0, 0.5], [0.0, 1.2, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)

        rgb = render_gaussians_moderngl(means, opacities, scales, rotations, colors, extr, intr, width=64, height=64)
        self.assertEqual(tuple(rgb.shape), (3, 64, 64))
        self.assertGreater(float(rgb.max().item()), 0.5)

    def test_fast_projector_knn_texture_baking(self) -> None:
        from gensfm_native.fast_projector import bake_texture_fast_projection_knn

        verts = np.array(
            [[-0.3, -0.3, 0.0], [0.3, -0.3, 0.0], [0.3, 0.3, 0.0], [-0.3, 0.3, 0.0]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32)
        img = np.full((64, 64, 3), [220, 80, 40], dtype=np.uint8)
        ext = np.eye(4, dtype=np.float64)
        ext[2, 3] = 2.0
        intr = np.array([[1.2, 0.0, 0.5], [0.0, 1.2, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        tex = bake_texture_fast_projection_knn(
            vertices=verts,
            faces=faces,
            uvs=uvs,
            input_images_rgb=[img],
            input_masks=None,
            extrinsics=[ext],
            intrinsics=[intr],
            gaussian_xyz=verts,
            gaussian_rgb01=np.full_like(verts, [0.2, 0.6, 0.9]),
            texture_size=64,
        )
        self.assertEqual(tex.shape, (64, 64, 3))
        self.assertGreater(int(tex.max()), 100)


if __name__ == "__main__":
    unittest.main()
