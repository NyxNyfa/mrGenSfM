#!/usr/bin/env bash
# Native Linux GPU Setup for mrGenSfM (Auto-Bootstrap, Zero-Compile Guaranteed)
# Creates <plugin_root>/venv (Python 3.11) and installs PyTorch CUDA + requirements-linux.txt.
# Also invoked automatically by LinuxNativeEngine on first launch if venv is not yet created.
set -euo pipefail

CUDA_INDEX="${CUDA_INDEX:-cu126}"
PLUGIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PLUGIN_ROOT}/venv"
VENV_PYTHON="${VENV_DIR}/bin/python"
REQ_FILE="${PLUGIN_ROOT}/requirements-linux.txt"

echo "============================================================"
echo "  mrGenSfM — Native Linux GPU Setup (Zero-Compile)          "
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -n 1 || true)"
    if [[ -n "${GPU_LINE}" ]]; then
        echo "[GPU] Detected: ${GPU_LINE} MB VRAM"
    fi
fi

# Check headless EGL library (needed by ModernGL on headless Linux)
if ! ldconfig -p 2>/dev/null | grep -q "libEGL.so"; then
    echo "[Hint] libEGL.so not detected. For headless Linux rendering, install: sudo apt-get install -y libegl1 libgl1"
fi

ensure_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    if [[ -x "${PLUGIN_ROOT}/.tools/uv" ]]; then
        echo "${PLUGIN_ROOT}/.tools/uv"
        return 0
    fi
    echo "[Setup] Installing portable uv into ${PLUGIN_ROOT}/.tools ..." >&2
    mkdir -p "${PLUGIN_ROOT}/.tools"
    UV_INSTALL_DIR="${PLUGIN_ROOT}/.tools" curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    if [[ -x "${PLUGIN_ROOT}/.tools/uv" ]]; then
        echo "${PLUGIN_ROOT}/.tools/uv"
        return 0
    fi
    return 1
}

UV_BIN="$(ensure_uv || true)"

if [[ ! -x "${VENV_PYTHON}" ]]; then
    if [[ -n "${UV_BIN}" ]]; then
        echo "[Setup] Creating Python 3.11 venv via uv at: ${VENV_DIR}"
        "${UV_BIN}" venv --python 3.11 --seed "${VENV_DIR}"
    elif command -v python3.11 >/dev/null 2>&1; then
        echo "[Setup] Creating Python 3.11 venv via python3.11 at: ${VENV_DIR}"
        python3.11 -m venv "${VENV_DIR}"
    else
        echo "[Setup] Creating venv via python3 at: ${VENV_DIR}"
        python3 -m venv "${VENV_DIR}"
    fi
else
    echo "[Setup] Reusing existing venv: ${VENV_DIR}"
fi

echo "[Setup] Installing PyTorch CUDA (${CUDA_INDEX}) Linux wheels..."
if [[ -n "${UV_BIN}" ]]; then
    "${UV_BIN}" pip install --python "${VENV_PYTHON}" torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}"
    echo "[Setup] Installing requirements-linux.txt..."
    "${UV_BIN}" pip install --python "${VENV_PYTHON}" -r "${REQ_FILE}"
else
    "${VENV_PYTHON}" -m pip install --upgrade pip
    "${VENV_PYTHON}" -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}"
    "${VENV_PYTHON}" -m pip install -r "${REQ_FILE}"
fi

# Sync Meshroom pipeline template if installed inside Meshroom/plugins/mrGenSfM
MESHROOM_ROOT="$(cd "${PLUGIN_ROOT}/../.." && pwd)"
SHARE_DIR="${MESHROOM_ROOT}/aliceVision/share/meshroom"
if [[ -d "${SHARE_DIR}" ]]; then
    for mg in "${PLUGIN_ROOT}"/meshroom/*.mg; do
        [[ -f "${mg}" ]] && cp -f "${mg}" "${SHARE_DIR}/$(basename "${mg}")"
    done
    echo "[Setup] Synced pipeline templates into ${SHARE_DIR}"
fi

echo "[Setup] Verifying Native Linux GPU runtime..."
"${VENV_PYTHON}" -c "import torch, torchvision, moderngl, xatlas, trimesh, rembg; print('Python:', __import__('sys').version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
echo ""
echo "[DONE] mrGenSfM Native Linux GPU setup complete! Launch Meshroom to use GenSfM."
