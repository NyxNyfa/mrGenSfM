# mrGenSfM: All-in-One Generative Structure-from-Motion Node for AliceVision Meshroom

<div align="center">

[![Meshroom](https://img.shields.io/badge/Meshroom-2025.1.0%2B-blue.svg?logo=blender&logoColor=white)](https://github.com/alicevision/Meshroom)
[![OS](https://img.shields.io/badge/OS-Windows%20Native%20%7C%20Linux%20Native-blue.svg)]()
[![CUDA](https://img.shields.io/badge/NVIDIA%20GPU-4GB%20Low--VRAM%20%7C%2010GB%2B%20High--VRAM-green.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MPL%202.0-brightgreen.svg)](LICENSE)

**A single modular Meshroom node that reconstructs complete 360° textured 3D meshes, 3D Gaussian Splats, and camera poses from just 2 to 4 uncalibrated photos — natively on Windows and Linux with automatic OS detection and zero-compile setup.**

</div>

---

## Overview

`mrGenSfM` is a self-contained plugin for **[AliceVision Meshroom 2025.1.0+](https://github.com/alicevision/Meshroom)** powered by 3D Flow-Matching diffusion ([GenSfM](https://arxiv.org/abs/2610.35522)). Instead of requiring 30–150+ sequential photos with >60% overlap, drop **2 to 4 random-angle object photos** into `CameraInit` and connect them to `GenSfM`:

```mermaid
flowchart LR
    CI["CameraInit\n(2-4 Random Photos)"] --> GSFM["GenSfM\n(Auto OS Engine + AI RemBG + 3D Diffusion)"]
    GSFM --> PUB["Publish_Outputs\n(OBJ / GLB / PLY / SfMData)"]
```

---

## Dual-OS Native GPU Architecture

`mrGenSfM` automatically detects your operating system (`sys.platform`) and selects the matching native GPU engine — there is **no manual execution backend dropdown** to configure:

| Host OS | Engine Module | Rendering & Sparse 3D Backend | Pre-Installer (Optional) | First-Launch Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Windows 10/11** | `gensfm_core/engines/windows_engine.py` | Pure-PyTorch `SparseConv3d` + ModernGL WGL (**Zero WSL, Zero Docker, Zero `nvcc`, Zero MSVC**) | `setup_windows.bat` (`setup_windows.ps1` + `requirements-windows.txt`) | Automatically runs `setup_windows.ps1` if `venv/` is missing, and downloads `dotblue/GenSfm` (~5.8 GB) to `models/gensfm_full/` |
| **Linux (Ubuntu/Debian/etc.)** | `gensfm_core/engines/linux_engine.py` | Auto-uses native `spconv` if installed, or seamlessly falls back to Pure-PyTorch `SparseConv3d` + ModernGL EGL (**Zero-Compile Guaranteed**) | `setup_linux.sh` (`requirements-linux.txt`) | Automatically runs `setup_linux.sh` if `venv/` is missing, and downloads `dotblue/GenSfm` (~5.8 GB) to `models/gensfm_full/` |

### GPU VRAM Profiles (`gpuProfile`)

`GenSfM` supports both workstation GPUs and 4GB laptop GPUs through a single `gpuProfile` parameter:

- **`auto` (Default):** Automatically inspects your NVIDIA GPU VRAM:
  - **$\ge$ 10 GB VRAM** $\rightarrow$ **`high_vram`** (full GPU-resident execution + CUDA FlexiCubes for maximum speed).
  - **4–8 GB VRAM** (e.g., RTX 3050 Laptop 4GB) $\rightarrow$ **`low_vram`** (sequential Stage 1 $\leftrightarrow$ Stage 2 CPU-GPU offloading, chunked FP32 `SparseGroupNorm32`, CPU-offloaded FlexiCubes, and pinned-memory ModernGL texture baking).
- **`high_vram`:** Force full GPU-resident mode ($\ge$ 10 GB VRAM).
- **`low_vram`:** Force memory-saving sequential offload mode (4–8 GB VRAM).

---

## Benchmark Results & Showcase

Evaluated on a consumer **4 GB NVIDIA GeForce RTX 3050 Laptop GPU** across **7 objects** (2 real-world physical artworks — *Arca Durga* at Museum Ranggawarsita and *The Wanderer* at Semarang Contemporary Art Gallery — plus all 5 official `dotb1ue/GenSfm` benchmark objects) and verified via controlled **same-GPU equivalence** on a **15 GB Colab Tesla T4**:

<div align="center">
  <img src="docs/benchmark_showcase.png" alt="mrGenSfM Complete 7-Object Benchmark Comparison" width="100%"/>
</div>

| Configuration | GPU | Peak Alloc / NVML VRAM | Outcome | Pose / Geometry Fidelity |
| :--- | :--- | :--- | :--- | :--- |
| **`mrGenSfM` Windows Native** (`Pure-PyTorch + ModernGL WGL`) | RTX 3050 (4 GB) | **3,168 / 3,501–3,516 MiB** | **7/7 PASS (100%)** | `ΔR = 0.01°–0.12°`, `F@0.05 = 100%` vs WSL2 |
| **`mrGenSfM` Linux / WSL2** (`spconv + nvdiffrast`) | RTX 3050 (4 GB) | **3,337 / 3,558 MiB** | **7/7 PASS (100%)** | Held-Out IoU `79.4%` (*Arca Durga*) / `87.1%` (*The Wanderer*) |
| **Unmodified Monolithic `dotb1ue/GenSfm`** | RTX 3050 (4 GB) | 3,035 / 3,739 MiB | **CUDA OOM (Stage 1)** | Fails during 7-module load |
| **Same-GPU Equivalence (`4-Pillar` vs `Monolithic`)** | Tesla T4 (15 GB) | **3,168 vs 10,527 MiB (`-69.9%`)** | **5/5 PASS (100%)** | **`ΔR = 0.00°, Δt = 0.00°, F@0.05 = 100.0%`** |

---

## Installation

### 1. Clone into Meshroom Plugins Folder

**Windows (PowerShell):**
```powershell
git clone https://github.com/NyxNyfa/mrGenSfM.git "D:\Meshroom\Meshroom-2025.1.0\plugins\mrGenSfM"
```

**Linux (Bash):**
```bash
git clone https://github.com/NyxNyfa/mrGenSfM.git "/path/to/Meshroom-2025.1.0/plugins/mrGenSfM"
```

> **Important (Windows):** Keep your Meshroom project (`.mg`) and input images in folder paths **without spaces** (e.g., `D:\Meshroom\projects\wagon.mg`).

### 2. Environment Setup (Automatic or Pre-Install)

- **For General Users (Zero-Step Auto-Install):** Simply open Meshroom, load `GenSfM`, and click **Start**. On the very first run, `mrGenSfM` automatically creates `plugins/mrGenSfM/venv` (Python 3.11), installs the OS-specific PyTorch CUDA binary wheels, and caches the pretrained model in `models/gensfm_full/`.
- **For Power Users (Manual Pre-Install before opening Meshroom):**
  - **Windows:** Double-click **`setup_windows.bat`** (or run `powershell -ExecutionPolicy Bypass -File setup_windows.ps1`).
  - **Linux:** Run `chmod +x setup_linux.sh && ./setup_linux.sh` (ensure headless EGL is present: `sudo apt-get install -y libegl1 libgl1`).
- **For Developers on Windows testing the Linux Engine (Optional WSL2):**
  - Run **`setup_wsl_dev.bat`** to bootstrap `setup_linux.sh` inside WSL2 Ubuntu for cross-OS development & testing. (Regular Windows users do **not** need WSL.)

---

## Quickstart in Meshroom 2025.1.0

1. Launch **Meshroom 2025.1.0**.
2. Go to **File $\rightarrow$ New Pipeline $\rightarrow$ GenSfM** (or open `plugins/mrGenSfM/meshroom/GenSfM.mg`).
3. Save the project to a path without spaces (**File $\rightarrow$ Save As**).
4. Drag & drop **2 to 4 photos** of an object into the **Image Gallery**.
5. Click **Start**.
6. **Double-click** the `GenSfM` node to inspect the reconstructed 3D textured mesh, Gaussian splats, and camera poses in the **3D Viewer**.

---

## Output Assets

Every execution generates complete Meshroom & 3D DCC assets:
- **`mesh.obj` + `mesh.mtl` + `mesh_texture.png`:** Watertight textured mesh in AliceVision coordinates (1024×1024 UV atlas).
- **`mesh.glb`:** glTF 2.0 binary PBR mesh (Y-up) for Blender, Unreal Engine, and Unity.
- **`gaussian.ply`:** 3D Gaussian Splatting point cloud.
- **`sfmData.abc` / `sfmData.sfm` / `sfmDataDense.abc`:** Recovered camera poses, intrinsics, and optional 24 orbital synthetic views for downstream AliceVision MVS nodes.

---

## Node Reference: `GenSfM`

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `input` | *(connected)* | `CameraInit.output` (`.sfm` / `.abc`) or image folder with 2–4 photos |
| `maskingStrategy` | `auto_rembg` | `auto_rembg` (built-in U2-Net), `existing_alpha`, `external_masks`, `auto_birefnet`, `auto_grabcut` |
| `viewSelectionMode` | `all_up_to_4` | `all_up_to_4`, `manual_indices`, `auto_diverse`, `uniform_spread` |
| `gpuProfile` | `auto` | `auto` (detects VRAM $\ge$ 10GB vs 4–8GB), `high_vram`, or `low_vram` |
| `steps` | `25` | Flow-matching denoising steps (`10`–`100`) |
| `optimizeTexture` | `True` | `True` = HQ 100-view ModernGL neural baking; `False` = Fast projection (~5s) |
| `generateSyntheticViews` | `24` | Orbital synthetic views exported to `sfmDataDense.abc` (`0` = disabled) |

---

## License

Plugin wrapper and native OS engines are licensed under **MPL-2.0** ([LICENSE](LICENSE)). Vendored `trellis` inference modules under `gensfm_native/trellis/` retain their upstream **MIT License** ([THIRD_PARTY_GENSFM.md](gensfm_native/THIRD_PARTY_GENSFM.md)).
