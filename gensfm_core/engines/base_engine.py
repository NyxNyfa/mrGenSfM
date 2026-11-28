"""
Shared GPU Reconstruction Core & Abstract OS Engine Base for mrGenSfM.

Supports both High-VRAM (>= 10 GB) and Low-VRAM (4–8 GB) NVIDIA GPUs natively on
Windows and Linux with:
  - Vendored inference-only `trellis` package (`gensfm_native/trellis`)
  - Pure-PyTorch `SparseConv3d` backend (or native `spconv` on Linux when installed)
  - High-VRAM mode: full GPU-resident execution + CUDA FlexiCubes for maximum speed
  - Low-VRAM mode: sequential Stage 1 -> Stage 2 -> Mesh/GS CPU-GPU offloading,
    chunked FP32 `SparseGroupNorm32`, and CPU-offloaded FlexiCubes (<4 GB VRAM)
  - Toggleable Texture Baking (`optimize_texture`):
      * True  (HQ): ModernGL GPU 3DGS 100-view shader + ModernGL UV FBO + PyTorch Adam baking
      * False (Fast): Direct multi-view photo projection + 3D Gaussian SH0 kNN occlusion fill
  - First-launch automatic model download (`dotblue/GenSfm` -> `<plugin_root>/models/gensfm_full`)
"""
from __future__ import annotations

import abc
import argparse
import gc
import json
import logging
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

DATA_TO_MESH = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
HIGH_VRAM_THRESHOLD_MB = 10000


def detect_nvidia_gpu_info() -> Tuple[bool, str, int]:
    """
    Detect whether a usable NVIDIA CUDA GPU is available on this machine.
    Returns `(has_gpu, gpu_name, total_vram_mb)`.
    """
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            props = torch.cuda.get_device_properties(0)
            return True, str(props.name), int(props.total_memory // (1024 * 1024))
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                return True, parts[0], int(float(parts[1]))
    except Exception:
        pass

    return False, "", 0


def resolve_gpu_profile(
    gpu_profile: str = "auto",
    logger: Optional[logging.Logger] = None,
) -> Tuple[str, bool]:
    """
    Resolve `gpu_profile` ('auto', 'high_vram', 'low_vram') into `(resolved_profile, low_vram_mode)`.
    """
    norm = (gpu_profile or "auto").strip().lower()
    if norm in ("high_vram", "high", "high_gpu"):
        return "high_vram", False
    if norm in ("low_vram", "low", "low_gpu"):
        return "low_vram", True

    has_gpu, gpu_name, vram_mb = detect_nvidia_gpu_info()
    if has_gpu and vram_mb >= HIGH_VRAM_THRESHOLD_MB:
        if logger:
            logger.info(
                f"[GPU Auto-Detect] Detected '{gpu_name}' ({vram_mb} MB VRAM >= 10 GB) -> gpuProfile='high_vram'."
            )
        return "high_vram", False

    if logger:
        if has_gpu:
            logger.info(
                f"[GPU Auto-Detect] Detected '{gpu_name}' ({vram_mb} MB VRAM < 10 GB) -> gpuProfile='low_vram'."
            )
        else:
            logger.warning(
                "[GPU Auto-Detect] NVIDIA GPU not detected in host process -> defaulting to gpuProfile='low_vram'."
            )
    return "low_vram", True


def _can_run_in_process() -> bool:
    """
    Return True if current Python interpreter is a full (non-frozen) runtime with
    ctypes.util + PyTorch CUDA + torchvision + moderngl + safetensors.
    Meshroom's cx_Freeze executable strips stdlib modules like ctypes.util, so it
    always delegates cleanly to `<plugin_root>/venv`.
    """
    if getattr(sys, "frozen", False):
        return False
    try:
        import ctypes.util  # noqa: F401
        import moderngl  # noqa: F401
        import safetensors  # noqa: F401
        import torch
        import torchvision  # noqa: F401

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _ensure_native_trellis_on_path(plugin_root: Path) -> Path:
    native_root = (plugin_root / "gensfm_native").resolve()
    if str(plugin_root.resolve()) not in sys.path:
        sys.path.insert(0, str(plugin_root.resolve()))
    if str(native_root) not in sys.path:
        sys.path.insert(0, str(native_root))
    return native_root


def _resolve_pretrained_bundle(
    pretrained_model: str,
    plugin_root: Path,
    logger: Optional[logging.Logger] = None,
) -> str:
    """
    Prefer local bundle under `<plugin_root>/models/gensfm_full`.
    On first launch, if `dotblue/GenSfm` is not cached locally yet, automatically
    downloads it from Hugging Face into `<plugin_root>/models/gensfm_full`.
    """
    local_candidate = Path(pretrained_model).expanduser()
    if local_candidate.is_dir() and (local_candidate / "pipeline.json").is_file():
        return str(local_candidate.resolve())

    if pretrained_model == "dotblue/GenSfm":
        bundled = plugin_root / "models" / "gensfm_full"
        if bundled.is_dir() and (bundled / "pipeline.json").is_file():
            return str(bundled.resolve())

        try:
            from huggingface_hub import snapshot_download

            bundled.mkdir(parents=True, exist_ok=True)
            if logger:
                logger.info(
                    f"[First Launch] Downloading pretrained model '{pretrained_model}' (~5.8 GB) into '{bundled}'..."
                )
            snapshot_download(
                repo_id=pretrained_model,
                local_dir=str(bundled),
            )
            if (bundled / "pipeline.json").is_file():
                return str(bundled.resolve())
        except Exception as exc:
            if logger:
                logger.warning(
                    f"[Model Cache] Local snapshot_download fallback ({exc}); delegating to GenSfMPipeline.from_pretrained()."
                )

    return pretrained_model


def _patch_chunked_sparse_groupnorm() -> None:
    """
    Patch `SparseGroupNorm32.forward` with exact chunked FP32 GroupNorm to avoid
    ~3.1 GiB FP32 temporary VRAM spikes during 256^3 SLatMeshDecoder upsampling on 4GB–8GB GPUs.
    """
    import torch
    import trellis.modules.sparse.norm as sp_norm

    def _chunked_sparse_groupnorm32_forward(self, x):
        feats = x.feats
        _, c = feats.shape
        g = self.num_groups
        cg = c // g
        out = torch.empty_like(feats)
        w = self.weight.float().view(g, cg) if self.weight is not None else None
        b = self.bias.float().view(g, cg) if self.bias is not None else None
        chunk = 65536
        for k in range(x.shape[0]):
            sl = x.layout[k]
            f_k = feats[sl]
            n_k = f_k.shape[0]
            if n_k == 0:
                continue
            sum_g = torch.zeros(g, dtype=torch.float32, device=feats.device)
            for s0 in range(0, n_k, chunk):
                blk = f_k[s0 : s0 + chunk].float().view(-1, g, cg)
                sum_g += blk.sum(dim=(0, 2))
            mean_g = sum_g / float(n_k * cg)
            var_g = torch.zeros(g, dtype=torch.float32, device=feats.device)
            for s0 in range(0, n_k, chunk):
                blk = f_k[s0 : s0 + chunk].float().view(-1, g, cg)
                diff = blk - mean_g.view(1, g, 1)
                var_g += (diff * diff).sum(dim=(0, 2))
            rstd_g = torch.rsqrt(var_g / float(n_k * cg) + self.eps)
            out_k = out[sl]
            for s0 in range(0, n_k, chunk):
                blk = f_k[s0 : s0 + chunk].float().view(-1, g, cg)
                normed = (blk - mean_g.view(1, g, 1)) * rstd_g.view(1, g, 1)
                if w is not None:
                    normed = normed * w.view(1, g, cg)
                if b is not None:
                    normed = normed + b.view(1, g, cg)
                out_k[s0 : s0 + chunk] = normed.view(-1, c).to(feats.dtype)
        return x.replace(out)

    sp_norm.SparseGroupNorm32.forward = _chunked_sparse_groupnorm32_forward


def _bake_texture_hq_moderngl(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    observations: List[np.ndarray],
    masks: List[np.ndarray],
    extrinsics: List[np.ndarray],
    intrinsics: List[np.ndarray],
    texture_size: int = 1024,
    near: float = 0.1,
    far: float = 10.0,
    lambda_tv: float = 1e-2,
    total_steps: int = 2000,
    engine_tag: str = "GPU Engine",
    logger: Optional[logging.Logger] = None,
) -> np.ndarray:
    """
    HQ neural multi-view texture optimization using ModernGL headless FBO UV rasterization
    and PyTorch `F.grid_sample` differentiable texture sampling (ZERO nvdiffrast required).
    """
    import cv2
    import torch
    import trellis.utils.postprocessing_utils as pu
    from gensfm_native.moderngl_renderer import sample_texture_pytorch

    gc.collect()
    torch.cuda.empty_cache()

    cpu_obs = [
        torch.from_numpy(obs).float().div_(255.0).flip(0).pin_memory()
        for obs in observations
    ]
    cpu_masks = [
        torch.from_numpy(m > 0).bool().flip(0).pin_memory()
        for m in masks
    ]

    verts_gpu = torch.tensor(vertices, dtype=torch.float32, device="cuda")
    faces_gpu = torch.tensor(faces.astype(np.int32), device="cuda")
    uvs_gpu = torch.tensor(uvs, dtype=torch.float32, device="cuda")

    views = [pu.extrinsics_to_view(torch.tensor(extr, device="cuda")) for extr in extrinsics]
    projections = [pu.intrinsics_to_perspective(torch.tensor(intr, device="cuda"), near, far) for intr in intrinsics]

    rastctx = pu.RastContext(backend="moderngl")
    cpu_uv: List[torch.Tensor] = []
    for i in range(len(views)):
        obs_shape = observations[i].shape
        with torch.no_grad():
            rast = pu.rasterize_triangle_faces(
                rastctx,
                verts_gpu[None],
                faces_gpu,
                obs_shape[1],
                obs_shape[0],
                uv=uvs_gpu[None],
                view=views[i],
                projection=projections[i],
            )
            cpu_uv.append(rast["uv"].detach().cpu().pin_memory())
            del rast
        if i % 15 == 0:
            torch.cuda.empty_cache()

    with torch.no_grad():
        uv_cov_mask = (
            1
            - pu.rasterize_triangle_faces(
                rastctx, (uvs_gpu * 2.0 - 1.0)[None], faces_gpu, texture_size, texture_size
            )["mask"][0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

    del verts_gpu, faces_gpu, uvs_gpu, views, projections
    gc.collect()
    torch.cuda.empty_cache()

    texture = torch.nn.Parameter(
        torch.zeros((1, texture_size, texture_size, 3), dtype=torch.float32, device="cuda")
    )
    optimizer = torch.optim.Adam([texture], betas=(0.5, 0.9), lr=1e-2)

    def _tv_loss(tex: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.l1_loss(tex[:, :-1, :, :], tex[:, 1:, :, :]) + torch.nn.functional.l1_loss(
            tex[:, :, :-1, :], tex[:, :, 1:, :]
        )

    num_views = len(cpu_uv)
    if logger:
        logger.info(
            f"[{engine_tag}] HQ ModernGL neural texture optimization ({num_views} views, {total_steps} steps)..."
        )
    for step in range(total_steps):
        optimizer.zero_grad()
        selected = int(np.random.randint(0, num_views))
        uv = cpu_uv[selected].to("cuda", non_blocking=True)
        obs = cpu_obs[selected].to("cuda", non_blocking=True)
        m = cpu_masks[selected].to("cuda", non_blocking=True)

        render = sample_texture_pytorch(texture, uv)[0]
        loss = torch.nn.functional.l1_loss(render[m], obs[m])
        if lambda_tv > 0:
            loss = loss + lambda_tv * _tv_loss(texture)
        loss.backward()
        optimizer.step()
        lr = 1e-5 + 0.5 * (1e-2 - 1e-5) * (1.0 + float(np.cos(np.pi * step / total_steps)))
        optimizer.param_groups[0]["lr"] = lr

        if logger and ((step + 1) % 500 == 0 or step == total_steps - 1):
            logger.info(f"[{engine_tag}] Texture step {step + 1}/{total_steps} - loss: {loss.item():.4f}")

    tex_u8 = np.clip(texture[0].flip(0).detach().cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    tex_u8 = cv2.inpaint(tex_u8, uv_cov_mask, 3, cv2.INPAINT_TELEA)

    del cpu_uv, cpu_obs, cpu_masks, optimizer, texture
    gc.collect()
    torch.cuda.empty_cache()
    return tex_u8


def execute_gpu_inference_in_process(
    image_paths: Sequence[Path],
    output_dir: Path,
    pretrained_model: str = "dotblue/GenSfm",
    stage1_checkpoint: str = "",
    stage2_checkpoint: str = "",
    seed: int = 1,
    steps: int = 25,
    gpu_profile: str = "auto",
    optimize_texture: bool = True,
    remove_background: bool = False,
    sparse_backend: str = "pytorch",
    engine_tag: str = "Native GPU",
    plugin_root: Optional[Path] = None,
    logger: Optional[logging.Logger] = None,
) -> Path:
    """
    Execute GenSfM GPU reconstruction directly in the current Python runtime.
    Supports both `high_vram` (>=10 GB) and `low_vram` (4–8 GB) modes.
    """
    if plugin_root is None:
        plugin_root = Path(__file__).resolve().parents[2]

    os.environ["SPARSE_BACKEND"] = sparse_backend
    os.environ["ATTN_BACKEND"] = "sdpa"
    os.environ["ATTN_BACKEND_WITH_ATTN_BIAS"] = "sdpa"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    _ensure_native_trellis_on_path(plugin_root)

    import torch
    import trimesh
    import trellis.evaluators.base as eval_base
    import trellis.representations.mesh.cube2mesh as c2m
    import trellis.utils.postprocessing_utils as pu
    from gensfm_native.fast_projector import bake_texture_fast_projection_knn
    from gensfm_native.moderngl_renderer import render_mesh_reprojections_moderngl
    from trellis import evaluators
    from trellis.pipelines.gensfm import (
        NATIVE_INFERENCE_OPTIONS,
        GenSfMPipeline,
        InputViews,
        source_intrinsics,
    )
    from trellis.utils.render_utils import render_multiview

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"[{engine_tag}] NVIDIA CUDA GPU is not available in the plugin Python runtime. "
            "Verify your NVIDIA driver and run setup_windows.bat (Windows) or setup_linux.sh (Linux)."
        )

    resolved_profile, low_vram_mode = resolve_gpu_profile(gpu_profile, logger=logger)
    if low_vram_mode:
        _patch_chunked_sparse_groupnorm()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    paths = [Path(p).resolve() for p in image_paths]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_pretrained = _resolve_pretrained_bundle(pretrained_model, plugin_root, logger=logger)
    if logger:
        logger.info(
            f"[{engine_tag}] Loading bundle '{resolved_pretrained}' "
            f"(SPARSE_BACKEND={sparse_backend}, gpu_profile={resolved_profile}, optimize_texture={optimize_texture})..."
        )

    pipeline = GenSfMPipeline.from_pretrained(resolved_pretrained)
    all_cfgs = dict(pipeline.model_cfgs)
    if stage1_checkpoint.strip():
        all_cfgs["denoiser"] = str(Path(stage1_checkpoint).resolve())
    if stage2_checkpoint.strip():
        all_cfgs["slat_denoiser"] = str(Path(stage2_checkpoint).resolve())

    options = dict(pipeline.inference)
    options.update(NATIVE_INFERENCE_OPTIONS)
    for key in ("ssuv_sampler_args", "slat_sampler_args"):
        if steps is not None:
            options[key]["params"]["steps"] = int(steps)
    crop_ratio = float(pipeline.preprocessing["crop_size_ratio"])
    del pipeline
    gc.collect()

    inputs = InputViews(paths, crop_ratio, remove_background)
    runtime_dir = output_dir / "_runtime_gpu"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1: Joint shape & camera pose generation
    stage1_cfgs = {k: all_cfgs[k] for k in ("denoiser", "ss_decoder", "suv_decoder") if k in all_cfgs}
    evaluator = evaluators.VisualImageConditionedMultiPoseSparseFlowMatchingEvaluator(
        stage1_cfgs, inputs, output_dir=str(runtime_dir), **options
    )
    for model in evaluator.models.values():
        model.eval()
    evaluator._init_image_cond_model()

    with torch.no_grad():
        cond = inputs.condition[None].to(evaluator.device)
        if logger:
            logger.info(f"[{engine_tag}] Stage 1: Joint shape & camera pose flow matching...")
        ssuv, _ = evaluator._sample_ssuv(cond=cond)
        extrinsics, intrinsics, _ = evaluator._solve_pose_from_ssuv(
            ssuv["ssuv_recon"].flatten(0, 1), ssuv["uv_volume_pred"].flatten(0, 1)
        )
        if logger:
            logger.info(f"[{engine_tag}] Solved camera poses for {len(paths)} views.")

        slat_cond_args = evaluator.get_inference_cond(cond, type="slat")

        if low_vram_mode:
            for role in ("denoiser", "ss_decoder", "suv_decoder"):
                if role in evaluator.models:
                    del evaluator.models[role]
            if hasattr(evaluator, "image_cond_model"):
                del evaluator.image_cond_model
            gc.collect()
            torch.cuda.empty_cache()

        # 2. Stage 2: Pose-aware SLat appearance & detailed geometry flow matching
        if logger:
            logger.info(f"[{engine_tag}] Stage 2: Pose-aware SLat flow matching (SPARSE_BACKEND={sparse_backend})...")
        evaluator.models["slat_denoiser"] = eval_base.build_model(all_cfgs["slat_denoiser"], device="cuda")
        evaluator.load({"slat_denoiser": all_cfgs["slat_denoiser"]})
        evaluator.models["slat_denoiser"].eval()

        noise = evaluator._make_randn_sparse_latent_from_ss(ssuv["ss_recon"])
        slat_cond_args["uvs"] = evaluator._make_sparse_uvs_from_pose(noise, extrinsics[None], intrinsics[None])

        res = evaluator.slat_sampler.sample(
            model=evaluator.models["slat_denoiser"],
            noise=noise,
            **slat_cond_args,
            **evaluator.slat_sampler_params,
            verbose=False,
        )
        pred_x_0 = res.samples

        if hasattr(evaluator, "normalization") and evaluator.normalization is not None:
            pred_x_0 = pred_x_0.replace(pred_x_0.feats * evaluator.std + evaluator.mean)
        elif "normalization" in options and options["normalization"] is not None:
            norm_mean = torch.tensor(options["normalization"]["mean"], dtype=torch.float32, device=pred_x_0.device).reshape(1, -1)
            norm_std = torch.tensor(options["normalization"]["std"], dtype=torch.float32, device=pred_x_0.device).reshape(1, -1)
            pred_x_0 = pred_x_0.replace(pred_x_0.feats * norm_std + norm_mean)

        del evaluator.models["slat_denoiser"], cond, ssuv, slat_cond_args, noise, res
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Decode 3D Mesh (CPU FlexiCubes for low_vram, GPU FlexiCubes for high_vram)
        if logger:
            flex_mode = "CPU-offloaded FlexiCubes" if low_vram_mode else "CUDA FlexiCubes"
            logger.info(f"[{engine_tag}] Stage 3: Decoding 3D Mesh ({flex_mode})...")
        evaluator.models["slat_decoder_mesh"] = eval_base.build_model(all_cfgs["slat_decoder_mesh"], device="cuda")
        evaluator.load({"slat_decoder_mesh": all_cfgs["slat_decoder_mesh"]})
        decoder_mesh = evaluator.models["slat_decoder_mesh"]
        decoder_mesh.eval()

        if low_vram_mode:
            decoder_mesh.mesh_extractor = c2m.SparseFeatures2Mesh(
                device="cpu",
                res=decoder_mesh.resolution * 4,
                use_color=decoder_mesh.rep_config.get("use_color", False),
            )

            def _cpu_to_rep(x):
                return [decoder_mesh.mesh_extractor(x[i].cpu(), training=decoder_mesh.training) for i in range(x.shape[0])]

            decoder_mesh.to_representation = _cpu_to_rep

        mesh_output = sum([decoder_mesh(pred_x_0[i : i + 1]) for i in range(pred_x_0.shape[0])], [])
        del evaluator.models["slat_decoder_mesh"]
        gc.collect()
        torch.cuda.empty_cache()

        # 4. Decode 3D Gaussians
        if logger:
            logger.info(f"[{engine_tag}] Stage 4: Decoding 3D Gaussian Splats...")
        evaluator.models["slat_decoder_gs"] = eval_base.build_model(all_cfgs["slat_decoder_gs"], device="cuda")
        evaluator.load({"slat_decoder_gs": all_cfgs["slat_decoder_gs"]})
        evaluator.models["slat_decoder_gs"].eval()
        gs_output = sum([evaluator.models["slat_decoder_gs"](pred_x_0[i : i + 1]) for i in range(pred_x_0.shape[0])], [])
        del evaluator.models["slat_decoder_gs"], evaluator, pred_x_0
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Postprocess mesh, parametrize UV, and bake texture
    mesh_rep = mesh_output[0]
    gs_rep = gs_output[0]
    gs_rep.save_ply(str(output_dir / "gaussian.ply"))

    if logger:
        logger.info(f"[{engine_tag}] Postprocessing mesh & UV unwrapping (xatlas)...")
    verts_np = mesh_rep.vertices.detach().cpu().numpy()
    faces_np = mesh_rep.faces.detach().cpu().numpy()
    verts_np, faces_np = pu.postprocess_mesh(
        verts_np,
        faces_np,
        simplify=True,
        simplify_ratio=0.95,
        fill_holes=True,
        fill_holes_max_hole_size=0.05,
        fill_holes_max_hole_nbe=int(250 * np.sqrt(1.0 - 0.95)),
        fill_holes_resolution=512 if low_vram_mode else 1024,
        fill_holes_num_views=300 if low_vram_mode else 1000,
        debug=False,
        verbose=False,
    )
    verts_np, faces_np, uvs_np = pu.parametrize_mesh(verts_np, faces_np)

    if optimize_texture:
        if logger:
            logger.info(f"[{engine_tag}] Rendering 100 orbital views via ModernGL 3DGS shader...")
        observations, mv_extr, mv_intr = render_multiview(gs_rep, resolution=1024, nviews=100)
        mv_masks = [np.any(obs > 0, axis=-1) for obs in observations]
        mv_extr_np = [mv_extr[i].detach().cpu().numpy() for i in range(len(mv_extr))]
        mv_intr_np = [mv_intr[i].detach().cpu().numpy() for i in range(len(mv_intr))]
        with torch.enable_grad():
            tex_u8 = _bake_texture_hq_moderngl(
                vertices=verts_np,
                faces=faces_np,
                uvs=uvs_np,
                observations=observations,
                masks=mv_masks,
                extrinsics=mv_extr_np,
                intrinsics=mv_intr_np,
                texture_size=1024,
                lambda_tv=0.01,
                total_steps=2000,
                engine_tag=engine_tag,
                logger=logger,
            )
    else:
        if logger:
            logger.info(f"[{engine_tag}] Fast Texture Mode: direct photo projection + 3D Gaussian kNN fill...")
        inp_imgs = [
            (cond_t.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            for cond_t in inputs.condition
        ]
        inp_masks = [
            (rgba_t[3].detach().cpu().numpy() > 0.5).astype(np.float32)
            for rgba_t in inputs.rgba
        ]
        g_xyz = gs_rep.get_xyz.detach().cpu().numpy()
        g_dc = gs_rep.get_features[:, 0, :].detach().cpu().numpy()
        g_rgb = np.clip(g_dc * 0.28209479177387814 + 0.5, 0.0, 1.0)
        tex_u8 = bake_texture_fast_projection_knn(
            vertices=verts_np,
            faces=faces_np,
            uvs=uvs_np,
            input_images_rgb=inp_imgs,
            input_masks=inp_masks,
            extrinsics=extrinsics.detach().cpu().numpy(),
            intrinsics=intrinsics.detach().cpu().numpy(),
            gaussian_xyz=g_xyz,
            gaussian_rgb01=g_rgb,
            texture_size=1024,
        )

    verts_yup = verts_np @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
    material = trimesh.visual.material.PBRMaterial(
        roughnessFactor=1.0,
        baseColorTexture=Image.fromarray(tex_u8),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
    )
    glb_mesh = trimesh.Trimesh(
        verts_yup,
        faces_np,
        visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material),
    )
    glb_mesh.export(output_dir / "mesh.glb")

    renders = render_mesh_reprojections_moderngl(glb_mesh, extrinsics, intrinsics, DATA_TO_MESH, resolution=518)
    for i, (cond_t, rgba_t, render_img) in enumerate(zip(inputs.condition, inputs.rgba, renders)):
        Image.fromarray(
            (cond_t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        ).save(output_dir / f"input-{i:02d}.png")
        Image.fromarray(
            (rgba_t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        ).save(output_dir / f"input-rgba-{i:02d}.png")
        Image.fromarray(render_img.astype(np.uint8)).save(output_dir / f"reprojection-{i:02d}.png")

    k_np = intrinsics.detach().cpu().numpy()
    cameras = {
        "convention": "OpenCV world-to-camera; normalized complete K; data coordinates are Z-up",
        "intrinsics": k_np.tolist(),
        "extrinsics": extrinsics.detach().cpu().tolist(),
        "intrinsics_source": source_intrinsics(k_np, inputs.records),
        "source_frame": "EXIF-oriented source image before foreground crop",
        "data_to_mesh": DATA_TO_MESH,
        "gt_assisted_alignment": False,
    }
    (output_dir / "cameras.json").write_text(json.dumps(cameras, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    run_meta = {
        "seed": int(seed),
        "steps": int(steps),
        "num_views": len(paths),
        "os_engine": engine_tag,
        "gpu_profile": resolved_profile,
        "low_vram": bool(low_vram_mode),
        "sparse_backend": sparse_backend,
        "texture_mode": "hq_moderngl" if optimize_texture else "fast_projection_knn",
        "pretrained": resolved_pretrained,
    }
    (output_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    if logger:
        logger.info(f"[{engine_tag}] Reconstruction completed cleanly: {output_dir}")
    return output_dir


class BaseOSGPUEngine(abc.ABC):
    """Abstract OS-specific GPU engine with automatic first-launch venv bootstrapping."""

    os_name: str = "generic"
    engine_tag: str = "Native GPU"

    def __init__(self, plugin_root: Optional[Path] = None) -> None:
        self.plugin_root = Path(plugin_root).resolve() if plugin_root else Path(__file__).resolve().parents[2]

    @abc.abstractmethod
    def venv_python_path(self) -> Path:
        """Return expected path to the plugin's isolated Python 3.11 interpreter."""

    @abc.abstractmethod
    def build_subprocess_env(self) -> Dict[str, str]:
        """Return clean environment variables for the OS-specific subprocess."""

    @abc.abstractmethod
    def resolve_sparse_backend(self) -> str:
        """Return preferred sparse 3D convolution backend ('pytorch' or 'spconv')."""

    @abc.abstractmethod
    def bootstrap_venv(self, logger: Optional[logging.Logger] = None) -> Path:
        """Automatically install the OS-specific Python venv & requirements on first launch."""

    def ensure_venv_ready(self, logger: Optional[logging.Logger] = None) -> Path:
        venv_py = self.venv_python_path()
        if venv_py.is_file():
            return venv_py
        if logger:
            logger.info(
                f"[{self.engine_tag}] First-launch setup: plugin venv not found at '{venv_py}'. "
                "Bootstrapping OS dependencies automatically..."
            )
        return self.bootstrap_venv(logger=logger)

    def run(
        self,
        image_paths: Sequence[Path],
        output_dir: Path,
        pretrained_model: str = "dotblue/GenSfm",
        stage1_checkpoint: str = "",
        stage2_checkpoint: str = "",
        seed: int = 1,
        steps: int = 25,
        gpu_profile: str = "auto",
        optimize_texture: bool = True,
        remove_background: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> Path:
        if _can_run_in_process():
            return execute_gpu_inference_in_process(
                image_paths=image_paths,
                output_dir=output_dir,
                pretrained_model=pretrained_model,
                stage1_checkpoint=stage1_checkpoint,
                stage2_checkpoint=stage2_checkpoint,
                seed=seed,
                steps=steps,
                gpu_profile=gpu_profile,
                optimize_texture=optimize_texture,
                remove_background=remove_background,
                sparse_backend=self.resolve_sparse_backend(),
                engine_tag=self.engine_tag,
                plugin_root=self.plugin_root,
                logger=logger,
            )

        venv_py = self.ensure_venv_ready(logger=logger)
        cmd: List[str] = [
            str(venv_py),
            "-m",
            "gensfm_core.engines.base_engine",
            "--images",
            *[str(Path(p).resolve()) for p in image_paths],
            "--output-dir",
            str(Path(output_dir).resolve()),
            "--pretrained",
            str(pretrained_model),
            "--seed",
            str(int(seed)),
            "--steps",
            str(int(steps)),
            "--gpu-profile",
            str(gpu_profile),
            "--sparse-backend",
            self.resolve_sparse_backend(),
            "--engine-tag",
            self.engine_tag,
        ]
        if stage1_checkpoint.strip():
            cmd.extend(["--stage1", str(stage1_checkpoint.strip())])
        if stage2_checkpoint.strip():
            cmd.extend(["--stage2", str(stage2_checkpoint.strip())])
        if not optimize_texture:
            cmd.append("--fast-texture")
        if remove_background:
            cmd.append("--remove-background")

        env = self.build_subprocess_env()
        if logger:
            logger.info(f"[{self.engine_tag}] Launching isolated plugin venv subprocess: {venv_py}")

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.plugin_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        captured: List[str] = []
        if proc.stdout:
            for line in iter(proc.stdout.readline, ""):
                text = line.rstrip()
                if text:
                    captured.append(text)
                    if logger:
                        logger.info(text)
            proc.stdout.close()
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(
                f"[{self.engine_tag}] GPU execution failed (exit code {proc.returncode}).\n"
                + "\n".join(captured[-80:])
            )
        return Path(output_dir).resolve()


def _cli_main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="mrGenSfM Native OS GPU Worker")
    parser.add_argument("--images", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=str, default="dotblue/GenSfm")
    parser.add_argument("--stage1", type=str, default="")
    parser.add_argument("--stage2", type=str, default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--gpu-profile", type=str, default="auto")
    parser.add_argument("--sparse-backend", type=str, default="pytorch")
    parser.add_argument("--engine-tag", type=str, default="Native GPU")
    parser.add_argument("--fast-texture", action="store_true")
    parser.add_argument("--remove-background", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    execute_gpu_inference_in_process(
        image_paths=args.images,
        output_dir=args.output_dir,
        pretrained_model=args.pretrained,
        stage1_checkpoint=args.stage1,
        stage2_checkpoint=args.stage2,
        seed=args.seed,
        steps=args.steps,
        gpu_profile=args.gpu_profile,
        optimize_texture=not args.fast_texture,
        remove_background=args.remove_background,
        sparse_backend=args.sparse_backend,
        engine_tag=args.engine_tag,
        logger=logging.getLogger("mrGenSfM.gpu"),
    )


if __name__ == "__main__":
    _cli_main()
