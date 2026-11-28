"""
Native Windows GPU Engine for mrGenSfM (Zero WSL, Zero Docker, Zero nvcc, Zero MSVC).

Automatically selected when `sys.platform == "win32"`.
If `<plugin_root>/venv/Scripts/python.exe` is missing on first launch, automatically
runs `setup_windows.ps1` to install Python 3.11 + PyTorch CUDA wheels + ModernGL WGL.
"""
from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, Optional

from gensfm_core.engines.base_engine import BaseOSGPUEngine


class WindowsNativeEngine(BaseOSGPUEngine):
    """Native Windows NVIDIA GPU engine (supports 4GB+ Low-VRAM and 10GB+ High-VRAM)."""

    os_name = "windows"
    engine_tag = "Windows Native GPU"

    def venv_python_path(self) -> Path:
        return (self.plugin_root / "venv" / "Scripts" / "python.exe").resolve()

    def resolve_sparse_backend(self) -> str:
        return "pytorch"

    def build_subprocess_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env["SPARSE_BACKEND"] = "pytorch"
        env["ATTN_BACKEND"] = "sdpa"
        env["ATTN_BACKEND_WITH_ATTN_BIAS"] = "sdpa"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONPATH"] = str(self.plugin_root)
        return env

    def bootstrap_venv(self, logger: Optional[logging.Logger] = None) -> Path:
        setup_ps1 = self.plugin_root / "setup_windows.ps1"
        if not setup_ps1.is_file():
            raise RuntimeError(
                f"[{self.engine_tag}] Missing installer script '{setup_ps1}'. "
                "Please re-clone mrGenSfM or restore setup_windows.ps1."
            )

        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(setup_ps1),
        ]
        if logger:
            logger.info(f"[{self.engine_tag}] Running first-launch installer: {setup_ps1.name} ...")

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.plugin_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        captured = []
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
                f"[{self.engine_tag}] Automatic Windows setup failed (exit {proc.returncode}).\n"
                + "\n".join(captured[-60:])
            )

        venv_py = self.venv_python_path()
        if not venv_py.is_file():
            raise RuntimeError(
                f"[{self.engine_tag}] Setup completed but '{venv_py}' was not created."
            )
        return venv_py
