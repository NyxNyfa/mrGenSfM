"""
Main OS-Aware GPU Reconstruction Orchestrator & CLI Dispatcher for mrGenSfM.

Automatically selects the native GPU engine matching the user's operating system:
  - Windows -> WindowsNativeEngine (Zero WSL, Zero Docker, Zero nvcc, Pure-PyTorch SparseConv3d + ModernGL WGL)
  - Linux   -> LinuxNativeEngine   (Native Linux CUDA / Pure-PyTorch SparseConv3d + ModernGL EGL)

Supports both High-VRAM (>=10 GB) and Low-VRAM (4-8 GB) NVIDIA GPUs via `gpu_profile`:
  - auto (default): auto-detects VRAM and selects `high_vram` or `low_vram`
  - high_vram:      full GPU-resident execution + CUDA FlexiCubes
  - low_vram:       sequential Stage 1/2 CPU-GPU offloading + chunked GroupNorm + CPU FlexiCubes
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from gensfm_core.camera_converter import (
    convert_cameras_json_to_sfm,
    synthesize_dense_views_and_sfm,
)
from gensfm_core.engines import get_os_engine
from gensfm_core.env_bootstrap import bootstrap_environment
from gensfm_core.masking import PreparedViewRecord, load_input_views, prepare_masked_views, select_views
from gensfm_core.mesh_converter import convert_glb_to_obj


@dataclass
class GenSfMRunnerConfig:
    """Configuration parameters for a single GenSfM node execution."""

    input_path: str
    output_dir: str
    gpu_profile: str = "auto"
    masking_mode: str = "auto_rembg"
    input_masks_folder: str = ""
    view_selection_mode: str = "all_up_to_4"
    selected_view_indices: str = "0,1,2,3"
    optimize_texture: bool = True
    seed: int = 1
    steps: int = 25
    generate_synthetic_views: int = 24
    pretrained_model: str = "dotblue/GenSfm"
    stage1_checkpoint: str = ""
    stage2_checkpoint: str = ""
    export_alicevision_sfm: bool = True
    verbose_level: str = "info"


@dataclass
class GenSfMRunnerResult:
    """Paths to all generated output artifacts in `{nodeCacheFolder}`."""

    output_dir: Path
    mesh_glb_path: Path
    mesh_obj_path: Path
    gaussian_ply_path: Path
    cameras_json_path: Path
    sfm_json_path: Optional[Path]
    sfm_abc_path: Optional[Path]
    masked_image_paths: List[Path]
    reprojection_paths: List[Path]
    sfm_dense_abc_path: Optional[Path] = None
    synthetic_view_paths: Optional[List[Path]] = None


def _sync_active_view_outputs(
    prepared_views: List[PreparedViewRecord],
    output_dir: Path,
    cameras_json_path: Optional[Path] = None,
) -> List[Path]:
    """
    Ensure `reprojection-{i:02d}.png` and `reprojection_<VIEW_ID>.png` both exist in output_dir,
    and patch `cameras.json`'s `intrinsics_source` so AliceVision SfMData intrinsics match
    the original CameraInit source images.
    """
    reproj_paths: List[Path] = []
    for idx, pv in enumerate(prepared_views):
        seq_reproj = output_dir / f"reprojection-{idx:02d}.png"
        view_reproj = output_dir / f"reprojection_{pv.view_descriptor.view_id}.png"
        if seq_reproj.is_file() and not view_reproj.is_file():
            shutil.copy2(seq_reproj, view_reproj)
        elif view_reproj.is_file() and not seq_reproj.is_file():
            shutil.copy2(view_reproj, seq_reproj)
        elif not seq_reproj.is_file() and not view_reproj.is_file():
            shutil.copy2(pv.rgb_cond_path, seq_reproj)
            shutil.copy2(pv.rgb_cond_path, view_reproj)
        reproj_paths.append(seq_reproj)

    if cameras_json_path is not None and cameras_json_path.is_file():
        try:
            cam_data = json.loads(cameras_json_path.read_text(encoding="utf-8"))
            intr_list = cam_data.get("intrinsics", [])
            if len(intr_list) == len(prepared_views):
                import numpy as np
                from gensfm_core.camera_converter import compute_source_intrinsics

                cam_data["intrinsics_source"] = compute_source_intrinsics(
                    [np.asarray(k, dtype=np.float64) for k in intr_list],
                    prepared_views,
                )
                cameras_json_path.write_text(json.dumps(cam_data, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    return reproj_paths


def run_gensfm_pipeline(
    config: GenSfMRunnerConfig,
    logger: Optional[logging.Logger] = None,
) -> GenSfMRunnerResult:
    """Execute the end-to-end mrGenSfM single-node GPU workflow for the current OS."""
    if logger is None:
        logger = logging.getLogger("mrGenSfM")

    bootstrap_environment(logger=logger)

    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load views from CameraInit SfMData (.sfm / .abc) or image directory
    all_views = load_input_views(config.input_path, logger=logger)
    selected_views = select_views(
        views=all_views,
        selection_mode=config.view_selection_mode,
        indices_str=config.selected_view_indices,
        max_views=4,
        logger=logger,
    )
    logger.info(
        f"Selected {len(selected_views)}/{len(all_views)} views: "
        f"{[v.image_path.name for v in selected_views]}"
    )

    # 2. Foreground masking & safe crop preparation (native OS plugin venv)
    prepared_views = prepare_masked_views(
        views=selected_views,
        output_dir=output_dir,
        masking_mode=config.masking_mode,
        input_masks_folder=config.input_masks_folder,
        allow_wsl_fallback=False,
        logger=logger,
    )
    rgba_paths = [pv.rgba_path for pv in prepared_views]

    # 3. Dispatch automatically to the OS-native GPU engine (Windows or Linux)
    engine = get_os_engine()
    logger.info(
        f"Using OS-native engine '{engine.engine_tag}' (os={engine.os_name}, gpu_profile={config.gpu_profile})"
    )
    engine.run(
        image_paths=rgba_paths,
        output_dir=output_dir,
        pretrained_model=config.pretrained_model,
        stage1_checkpoint=config.stage1_checkpoint,
        stage2_checkpoint=config.stage2_checkpoint,
        seed=config.seed,
        steps=config.steps,
        gpu_profile=config.gpu_profile,
        optimize_texture=config.optimize_texture,
        remove_background=False,
        logger=logger,
    )

    # 4. Standardize Meshroom 3D & 2D outputs (mesh.obj + mesh.mtl + mesh_texture.png)
    mesh_glb_path = output_dir / "mesh.glb"
    mesh_obj_path = output_dir / "mesh.obj"
    gaussian_ply_path = output_dir / "gaussian.ply"
    cameras_json_path = output_dir / "cameras.json"

    if mesh_glb_path.is_file() and not mesh_obj_path.is_file():
        convert_glb_to_obj(mesh_glb_path, mesh_obj_path, logger=logger)

    reproj_paths = _sync_active_view_outputs(prepared_views, output_dir, cameras_json_path=cameras_json_path)

    # 5. Convert cameras.json -> AliceVision sfmData.sfm and sfmData.abc
    sfm_json_path: Optional[Path] = None
    sfm_abc_path: Optional[Path] = None
    sfm_dense_abc_path: Optional[Path] = None
    synthetic_view_paths: List[Path] = []
    if config.export_alicevision_sfm and cameras_json_path.is_file():
        sfm_json_path, sfm_abc_path = convert_cameras_json_to_sfm(
            cameras_json_path=cameras_json_path,
            views=selected_views,
            output_sfm_path=output_dir / "sfmData.sfm",
            output_abc_path=output_dir / "sfmData.abc",
            mesh_vertices_for_landmarks=None,
            mesh_colors_for_landmarks=None,
            max_landmarks=0,
            logger=logger,
        )

        # 6. Sparse-to-Dense View Synthesis for downstream MVS nodes
        if config.generate_synthetic_views > 0 and mesh_glb_path.is_file():
            _, sfm_dense_abc_path, synthetic_view_paths = synthesize_dense_views_and_sfm(
                mesh_glb_path=mesh_glb_path,
                cameras_json_path=cameras_json_path,
                original_views=selected_views,
                output_dir=output_dir,
                num_synthetic_views=config.generate_synthetic_views,
                logger=logger,
            )
        elif sfm_abc_path is not None and sfm_abc_path.is_file():
            sfm_dense_abc_path = output_dir / "sfmDataDense.abc"
            shutil.copy2(sfm_abc_path, sfm_dense_abc_path)
            if sfm_json_path is not None and sfm_json_path.is_file():
                shutil.copy2(sfm_json_path, output_dir / "sfmDataDense.sfm")

    return GenSfMRunnerResult(
        output_dir=output_dir,
        mesh_glb_path=mesh_glb_path,
        mesh_obj_path=mesh_obj_path,
        gaussian_ply_path=gaussian_ply_path,
        cameras_json_path=cameras_json_path,
        sfm_json_path=sfm_json_path,
        sfm_abc_path=sfm_abc_path,
        masked_image_paths=rgba_paths,
        reprojection_paths=reproj_paths,
        sfm_dense_abc_path=sfm_dense_abc_path,
        synthetic_view_paths=synthetic_view_paths,
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="mrGenSfM Native OS GPU Runner for AliceVision Meshroom")
    parser.add_argument("--input", required=True, help="Input SfMData (.sfm/.abc) or image directory")
    parser.add_argument("--output-dir", required=True, help="Output cache directory")
    parser.add_argument(
        "--gpu-profile",
        default="auto",
        choices=["auto", "high_vram", "low_vram"],
    )
    parser.add_argument("--masking-mode", default="auto_rembg")
    parser.add_argument("--input-masks", default="")
    parser.add_argument("--view-selection-mode", default="all_up_to_4")
    parser.add_argument("--selected-view-indices", default="0,1,2,3")
    parser.add_argument("--optimize-texture", action="store_true", default=True)
    parser.add_argument("--fast-texture", dest="optimize_texture", action="store_false")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--generate-synthetic-views", type=int, default=24)
    parser.add_argument("--pretrained", default="dotblue/GenSfm")
    parser.add_argument("--stage1", default="")
    parser.add_argument("--stage2", default="")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    cfg = GenSfMRunnerConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        gpu_profile=args.gpu_profile,
        masking_mode=args.masking_mode,
        input_masks_folder=args.input_masks,
        view_selection_mode=args.view_selection_mode,
        selected_view_indices=args.selected_view_indices,
        optimize_texture=args.optimize_texture,
        seed=args.seed,
        steps=args.steps,
        generate_synthetic_views=args.generate_synthetic_views,
        pretrained_model=args.pretrained,
        stage1_checkpoint=args.stage1,
        stage2_checkpoint=args.stage2,
    )
    run_gensfm_pipeline(cfg)


if __name__ == "__main__":
    main()
