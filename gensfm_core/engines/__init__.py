"""
OS-Aware Dual-Engine Dispatcher for mrGenSfM (Windows Native & Linux Native GPU Engines).

Automatically selects the right native GPU engine based on `sys.platform`:
  - Windows (`win32`)  -> WindowsNativeEngine (Zero WSL, Zero nvcc, Pure-PyTorch SparseConv3d + ModernGL WGL)
  - Linux   (`linux*`) -> LinuxNativeEngine   (Native Linux CUDA / Pure-PyTorch SparseConv3d + ModernGL EGL)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from gensfm_core.engines.base_engine import (
    BaseOSGPUEngine,
    detect_nvidia_gpu_info,
    resolve_gpu_profile,
)
from gensfm_core.engines.linux_engine import LinuxNativeEngine
from gensfm_core.engines.windows_engine import WindowsNativeEngine


def get_os_engine(
    plugin_root: Optional[Path] = None,
    platform_override: Optional[str] = None,
) -> BaseOSGPUEngine:
    """Return the native GPU engine matching the host operating system."""
    plat = (platform_override or sys.platform).lower()
    if plat.startswith("win"):
        return WindowsNativeEngine(plugin_root=plugin_root)
    if plat.startswith("linux"):
        return LinuxNativeEngine(plugin_root=plugin_root)
    raise RuntimeError(
        f"Unsupported operating system '{plat}' for mrGenSfM GPU reconstruction. "
        "mrGenSfM supports Native Windows (NVIDIA GPU >= 4GB) and Native Linux (NVIDIA GPU >= 4GB)."
    )


__all__ = [
    "BaseOSGPUEngine",
    "LinuxNativeEngine",
    "WindowsNativeEngine",
    "detect_nvidia_gpu_info",
    "get_os_engine",
    "resolve_gpu_profile",
]
