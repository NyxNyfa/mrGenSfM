__version__ = "1.0"

from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL


class GenSfM(desc.Node):
    """
    Sparse Random-View AI Initialization & 3D Reconstruction Node (`GenSfM`)
    for AliceVision Meshroom 2025.1.0+.

    Automatically uses the native GPU engine for your operating system (Windows or Linux),
    with automatic first-launch setup and support for both Low-VRAM (4-8 GB) and High-VRAM (>=10 GB) GPUs.
    """

    gpu = desc.Level.INTENSIVE
    size = desc.DynamicNodeSize("input")
    category = "Sparse Reconstruction / AI"
    documentation = """
Sparse Random-View AI Initialization & 3D Reconstruction Node (`GenSfM`) for AliceVision Meshroom.

### All-in-One 2-to-4 Photo 3D Reconstruction (Native Windows & Linux GPU)
Standard photogrammetry requires 30-150+ sequential photos with >60% overlap. With `GenSfM`, you only need **2 to 4 uncalibrated photos of an object from random angles**:
1. Drop 2 to 4 random photos of an object into **Meshroom** (`CameraInit`).
2. Connect `CameraInit.output` to `GenSfM.input` (or open **File -> New Pipeline -> GenSfM**).
3. `GenSfM` automatically detects your OS (**Windows Native** or **Linux Native**) and GPU VRAM (**High-VRAM >=10 GB** or **Low-VRAM 4-8 GB**), removes backgrounds, solves camera poses, and generates a complete 360-degree textured mesh (`mesh.obj` / `mesh.glb`), 3D Gaussian Splats (`gaussian.ply`), and AliceVision SfMData (`sfmData.abc` / `sfmDataDense.abc`).
4. **How to View 3D Results in Meshroom Viewport**:
   - **Double-click** the `GenSfM` node in the Graph Editor (or click the **Eye icon**) to display the textured 3D mesh and camera frustums in the **3D Viewer**.
"""

    inputs = [
        desc.File(
            name="input",
            label="Input",
            description="Path to sfmData (.sfm / .abc) from CameraInit or directory containing 2-4 random object photos.",
            value="",
        ),
        desc.File(
            name="inputMasks",
            label="Input Masks",
            description="Optional path to RGBA/grayscale masks folder from mrSegmentation when maskingStrategy='external_masks'.",
            value="",
        ),
        desc.ChoiceParam(
            name="maskingStrategy",
            label="Masking Strategy",
            description="Foreground segmentation strategy for isolating the target object (RGBA):\n"
                        " - auto_rembg: Automatic background removal (U2-Net / RemBG).\n"
                        " - existing_alpha: Use existing PNG alpha channel.\n"
                        " - external_masks: Combine RGB from CameraInit with masks from inputMasks (mrSegmentation).\n"
                        " - auto_birefnet: High-precision local matting reusing BiRefNet from mrSegmentation if installed.\n"
                        " - auto_grabcut: Fast OpenCV center-object GrabCut segmentation.",
            value="auto_rembg",
            values=[
                "auto_rembg",
                "existing_alpha",
                "external_masks",
                "auto_birefnet",
                "auto_grabcut",
            ],
            exclusive=True,
        ),
        desc.ChoiceParam(
            name="viewSelectionMode",
            label="View Selection Mode",
            description="How to select 2 to 4 photos from CameraInit:\n"
                        " - all_up_to_4: Take the first 2-4 photos sequentially.\n"
                        " - manual_indices: Use the comma-separated indices in Selected Indices.\n"
                        " - auto_diverse: Automatically pick the 4 most visually diverse & sharp views.\n"
                        " - uniform_spread: Evenly space 4 views across the dataset.\n"
                        " - ai_smart_select: Alias for feature-based diverse view selection.",
            value="all_up_to_4",
            values=[
                "all_up_to_4",
                "manual_indices",
                "auto_diverse",
                "uniform_spread",
                "ai_smart_select",
            ],
            exclusive=True,
        ),
        desc.StringParam(
            name="selectedIndices",
            label="Selected Indices",
            description="Comma-separated 0-based photo indices when viewSelectionMode='manual_indices' (e.g. '0,1,2,3').",
            value="0,1,2,3",
        ),
        desc.ChoiceParam(
            name="gpuProfile",
            label="GPU Profile",
            description="VRAM optimization profile for your NVIDIA GPU (OS engine is auto-detected):\n"
                        " - auto: Automatically selects high_vram if VRAM >= 10 GB, otherwise low_vram (4-8 GB).\n"
                        " - high_vram: Full GPU-resident execution + CUDA FlexiCubes for maximum speed (>= 10 GB VRAM).\n"
                        " - low_vram: Sequential CPU-GPU offloading + chunked GroupNorm + CPU FlexiCubes (4-8 GB VRAM).",
            value="auto",
            values=["auto", "high_vram", "low_vram"],
            exclusive=True,
            invalidate=False,
        ),
        desc.IntParam(
            name="seed",
            label="Random Seed",
            description="Random seed for Stage 1 & Stage 2 diffusion denoising (range 0 - 2147483647).",
            value=1,
            range=(0, 2147483647, 1),
        ),
        desc.IntParam(
            name="steps",
            label="Denoising Steps",
            description="Number of flow-matching denoising steps for Stage 1 and Stage 2 (range 10 - 100).",
            value=25,
            range=(10, 100, 1),
        ),
        desc.BoolParam(
            name="optimizeTexture",
            label="Optimize Texture (HQ)",
            description="Enable full multi-view neural optimization for sharp, seamless, photorealistic textures.\n"
                        " - Checked (Default): 100-view orbital ModernGL neural texture optimization.\n"
                        " - Unchecked: Fast draft texture projection (~5 secs).",
            value=True,
        ),
        desc.IntParam(
            name="generateSyntheticViews",
            label="Generate Synthetic Views",
            description="Number of dense synthetic 360-deg orbital multi-view images to render from the reconstructed 3D model "
                        "(default 24 -> sfmDataDense.abc for Dense MVS; 0 = disabled).",
            value=24,
            range=(0, 72, 4),
        ),
        desc.StringParam(
            name="pretrainedModel",
            label="Pretrained Model",
            description="Hugging Face repository ID or local model directory (auto-downloaded to models/gensfm_full on first launch).",
            value="dotblue/GenSfm",
            advanced=True,
        ),
        desc.File(
            name="stage1Checkpoint",
            label="Stage 1 Checkpoint",
            description="Optional custom Stage 1 checkpoint path.",
            value="",
            advanced=True,
        ),
        desc.File(
            name="stage2Checkpoint",
            label="Stage 2 Checkpoint",
            description="Optional custom Stage 2 checkpoint path.",
            value="",
            advanced=True,
        ),
        desc.BoolParam(
            name="exportAliceVisionSfm",
            label="Export AliceVision SfMData",
            description="Convert predicted cameras.json into AliceVision sfmData.abc and sfmData.sfm for 3D Viewer and downstream nodes.",
            value=True,
            advanced=True,
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug, trace).",
            value="info",
            values=VERBOSE_LEVEL,
            exclusive=True,
            invalidate=False,
        ),
    ]

    outputs = [
        desc.File(
            name="outputMeshObj",
            label="Textured Mesh",
            description="Textured 3D mesh (.obj + .mtl + mesh_texture.png) in AliceVision coordinate system, ready for 3D Viewer, MeshFiltering, or Texturing.",
            semantic="3d",
            value="{nodeCacheFolder}/mesh.obj",
            group="",
        ),
        desc.File(
            name="outputSfMData",
            label="SfMData",
            description="Primary sparse SfM output: camera intrinsics and predicted extrinsic poses in AliceVision SfMData (.abc) format.",
            semantic="3d",
            value="{nodeCacheFolder}/sfmData.abc",
            group="",
        ),
        desc.File(
            name="outputMeshGlb",
            label="GLB Mesh",
            description="Native GenSfM textured 3D mesh in glTF 2.0 binary (.glb) Y-up coordinates.",
            value="{nodeCacheFolder}/mesh.glb",
            group="",
        ),
        desc.File(
            name="outputGaussianPly",
            label="Gaussian Splats",
            description="3D Gaussian Splatting representation (.ply), compatible with mrGSplat and 3D point cloud viewers.",
            value="{nodeCacheFolder}/gaussian.ply",
            group="",
        ),
        desc.File(
            name="outputSfMDataDense",
            label="Dense SfMData",
            description="Enriched SfMData (.abc) containing the original views plus synthetic 360-degree orbital multi-view renders for PrepareDenseScene and full MVS photogrammetry.",
            value="{nodeCacheFolder}/sfmDataDense.abc",
            group="",
        ),
        desc.File(
            name="outputMeshMtl",
            label="Mesh Material",
            description="Wavefront material definition linking mesh.obj to mesh_texture.png.",
            value="{nodeCacheFolder}/mesh.mtl",
            group="",
            advanced=True,
        ),
        desc.File(
            name="outputMeshTexture",
            label="Mesh Texture",
            description="360-degree diffuse texture map for mesh.obj.",
            semantic="image",
            value="{nodeCacheFolder}/mesh_texture.png",
            group="",
            advanced=True,
        ),
        desc.File(
            name="outputCamerasJson",
            label="Cameras",
            description="Predicted camera extrinsics, normalized intrinsics, and data_to_mesh matrix from GenSfM.",
            value="{nodeCacheFolder}/cameras.json",
            group="",
            advanced=True,
        ),
        desc.File(
            name="outputMaskedInputs",
            label="Masked Inputs",
            description="Cropped and background-segmented RGBA object images for inspection in the 2D Viewer.",
            semantic="imageList",
            value="{nodeCacheFolder}/input-rgba-*.png",
            group="",
            advanced=True,
        ),
        desc.File(
            name="outputReprojections",
            label="Reprojections",
            description="Rendered textured mesh from predicted camera viewpoints to validate pose accuracy in the 2D Viewer.",
            semantic="imageList",
            value="{nodeCacheFolder}/reprojection-*.png",
            group="",
            advanced=True,
        ),
        desc.File(
            name="outputSfMDataJson",
            label="SfMData JSON",
            description="Recovered camera poses and intrinsics in AliceVision JSON (.sfm) format for downstream nodes.",
            value="{nodeCacheFolder}/sfmData.sfm",
            group="",
            advanced=True,
        ),
        desc.File(
            name="outputReprojectionByView",
            label="Reprojection",
            description="Rendered mesh reprojection synced with the selected viewpoint in the Image Gallery.",
            semantic="image",
            value="{nodeCacheFolder}/reprojection_<VIEW_ID>.png",
            group="",
            advanced=True,
        ),
        desc.File(
            name="outputMaskByView",
            label="Foreground Mask",
            description="Foreground RGBA mask synced with the selected viewpoint in the Image Gallery.",
            semantic="image",
            value="{nodeCacheFolder}/mask_<VIEW_ID>.png",
            group="",
            advanced=True,
        ),
    ]

    def processChunk(self, chunk):
        import sys
        from pathlib import Path

        try:
            chunk.logManager.start(chunk.node.verboseLevel.value)

            plugin_root = Path(__file__).resolve().parents[2]
            if str(plugin_root) not in sys.path:
                sys.path.insert(0, str(plugin_root))

            from gensfm_core.env_bootstrap import bootstrap_environment

            bootstrap_environment(plugin_root=plugin_root, logger=chunk.logger)

            from gensfm_core.gensfm_runner import GenSfMRunnerConfig, run_gensfm_pipeline

            input_val = chunk.node.input.value
            if not input_val:
                raise ValueError("GenSfM input attribute is empty. Connect CameraInit.output or provide an image folder.")

            output_dir = Path(chunk.node.outputMeshObj.value).resolve().parent
            output_dir.mkdir(parents=True, exist_ok=True)

            config = GenSfMRunnerConfig(
                input_path=str(input_val),
                output_dir=str(output_dir),
                gpu_profile=str(chunk.node.gpuProfile.value),
                masking_mode=str(chunk.node.maskingStrategy.value),
                input_masks_folder=str(chunk.node.inputMasks.value or ""),
                view_selection_mode=str(chunk.node.viewSelectionMode.value),
                selected_view_indices=str(chunk.node.selectedIndices.value),
                seed=int(chunk.node.seed.value),
                steps=int(chunk.node.steps.value),
                optimize_texture=bool(chunk.node.optimizeTexture.value),
                generate_synthetic_views=int(chunk.node.generateSyntheticViews.value),
                pretrained_model=str(chunk.node.pretrainedModel.value or "dotblue/GenSfm"),
                stage1_checkpoint=str(chunk.node.stage1Checkpoint.value or ""),
                stage2_checkpoint=str(chunk.node.stage2Checkpoint.value or ""),
                export_alicevision_sfm=bool(chunk.node.exportAliceVisionSfm.value),
                verbose_level=str(chunk.node.verboseLevel.value),
            )

            chunk.logger.info(
                f"Starting mrGenSfM: os={sys.platform}, gpuProfile={config.gpu_profile}, "
                f"masking={config.masking_mode}, optimize_texture={config.optimize_texture}, steps={config.steps}"
            )
            result = run_gensfm_pipeline(config=config, logger=chunk.logger)
            chunk.logger.info(
                f"mrGenSfM completed successfully. Mesh: {result.mesh_obj_path}, SfMData: {result.sfm_abc_path}"
            )
        except Exception as exc:
            chunk.logger.error(f"mrGenSfM failed: {exc}")
            raise
        finally:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as cleanup_exc:
                chunk.logger.debug(f"CUDA cache cleanup skipped: {cleanup_exc}")
            chunk.logManager.end()
