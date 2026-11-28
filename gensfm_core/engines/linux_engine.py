"""
Native Linux GPU Engine for mrGenSfM (Auto-Bootstrap, Zero-Compile Guaranteed).

Automatically selected when `sys.platform.startswith("linux")`.
- If `<plugin_root>/venv/bin/python` is missing on first launch, automatically runs
  `setup_linux.sh` to install Python 3.11 + PyTorch CUDA wheels + ModernGL EGL.
- Uses native `spconv` if installed in the Linux venv, otherwise seamlessly uses
  the Pure-PyTorch `SparseConv3d` backend + ModernGL EGL headless renderer.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, Optional

from gensfm_core.engines.base_engine import BaseOSGPUEngine


class LinuxNativeEngine(BaseOSGPUEngine):
    """Native Linux NVIDIA GPU engine (supports 4GB+ Low-VRAM and 10GB+ High-VRAM)."""

    os_name = "linux"
    engine_tag = "Linux Native GPU"

    def venv_python_path(self) -> Path:
        return (self.plugin_root / "venv" / "bin" / "python").resolve()

    def resolve_sparse_backend(self) -> str:
        forced = os.environ.get("SPARSE_BACKEND", "").strip().lower()
        if forced in ("pytorch", "spconv"):
            return forced
        if importlib.util.find_spec("spconv") is not None:
            return "spconv"
        return "pytorch"

    def build_subprocess_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env["SPARSE_BACKEND"] = self.resolve_sparse_backend()
        env["ATTN_BACKEND"] = "sdpa"
        env["ATTN_BACKEND_WITH_ATTN_BIAS"] = "sdpa"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONPATH"] = str(self.plugin_root)
        return env

    def bootstrap_venv(self, logger: Optional[logging.Logger] = None) -> Path:
        setup_sh = self.plugin_root / "setup_linux.sh"
        if not setup_sh.is_file():
            raise RuntimeError(
                f"[{self.engine_tag}] Missing installer script '{setup_sh}'. "
                "Please re-clone mrGenSfM or restore setup_linux.sh."
            )

        cmd = ["bash", str(setup_sh)]
        if logger:
            logger.info(f"[{self.engine_tag}] Running first-launch installer: {setup_sh.name} ...")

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
                f"[{self.engine_tag}] Automatic Linux setup failed (exit {proc.returncode}).\n"
                + "\n".join(captured[-60:])
            )

        venv_py = self.venv_python_path()
        if not venv_py.is_file():
            raise RuntimeError(
                f"[{self.engine_tag}] Setup completed but '{venv_py}' was not created."
            )
        return venv_py
