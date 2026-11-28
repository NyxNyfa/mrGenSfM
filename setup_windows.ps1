<#
.SYNOPSIS
    Native Windows GPU Setup for mrGenSfM (Zero WSL, Zero Docker, Zero nvcc, Zero Visual Studio).
    Creates <plugin_root>\venv (Python 3.11) and installs PyTorch CUDA + requirements-windows.txt.
    Also invoked automatically by WindowsNativeEngine on first launch if venv is not yet created.
#>
param(
    [string]$CudaIndex = "cu126",
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"
$PluginRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $PluginRoot "venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  mrGenSfM — Native Windows GPU Setup (Zero WSL / nvcc)     " -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Detect NVIDIA GPU info (informational)
try {
    $smiOut = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0 -and $smiOut) {
        $first = ($smiOut -split "`n")[0].Trim()
        $parts = $first -split ","
        if ($parts.Count -ge 2) {
            $vramMb = [double]$parts[1].Trim()
            $mode = if ($vramMb -ge 10000) { "high_vram" } else { "low_vram" }
            Write-Host "[GPU] Detected $($parts[0].Trim()) ($vramMb MB VRAM) -> Auto gpuProfile: $mode" -ForegroundColor Green
        }
    }
} catch {}

if ($ForceRecreate -and (Test-Path $VenvDir)) {
    Write-Host "[Setup] Removing existing venv..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $VenvDir
}

function Find-Python311 {
    try {
        $p = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $p -and (Test-Path $p.Trim())) { return $p.Trim() }
    } catch {}
    foreach ($c in @("$env:LOCALAPPDATA\Programs\Python\Python311\python.exe", "C:\Python311\python.exe")) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

function Ensure-Uv {
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($uvCmd) { return $uvCmd.Source }
    $localUv = Join-Path $PluginRoot ".tools\uv.exe"
    if (Test-Path $localUv) { return $localUv }

    Write-Host "[Setup] Installing portable uv (fast Python 3.11 + binary wheel manager)..." -ForegroundColor Cyan
    $toolsDir = Join-Path $PluginRoot ".tools"
    New-Item -ItemType Directory -Path $toolsDir -Force | Out-Null
    $env:UV_INSTALL_DIR = $toolsDir
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    if (Test-Path $localUv) { return $localUv }
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($uvCmd) { return $uvCmd.Source }
    return $null
}

if (-not (Test-Path $VenvPython)) {
    $py311 = Find-Python311
    $uvExe = Ensure-Uv
    if ($uvExe) {
        Write-Host "[Setup] Creating Python 3.11 venv via uv at: $VenvDir" -ForegroundColor Cyan
        & $uvExe venv --python 3.11 --seed "$VenvDir"
        if ($LASTEXITCODE -ne 0) { throw "uv venv creation failed." }
    } elseif ($py311) {
        Write-Host "[Setup] Creating Python 3.11 venv via $py311 at: $VenvDir" -ForegroundColor Cyan
        & $py311 -m venv "$VenvDir"
        if ($LASTEXITCODE -ne 0) { throw "Python 3.11 venv creation failed." }
    } else {
        throw "Could not locate Python 3.11 or uv. Install Python 3.11 and re-run setup_windows.bat."
    }
} else {
    Write-Host "[Setup] Reusing existing venv: $VenvDir" -ForegroundColor Green
}

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$localUv = Join-Path $PluginRoot ".tools\uv.exe"
$uvBin = if ($uvCmd) { $uvCmd.Source } elseif (Test-Path $localUv) { $localUv } else { $null }
$reqFile = Join-Path $PluginRoot "requirements-windows.txt"

Write-Host "[Setup] Installing PyTorch CUDA ($CudaIndex) Windows wheels (bundled CUDA DLLs)..." -ForegroundColor Cyan
if ($uvBin) {
    & $uvBin pip install --python "$VenvPython" torch torchvision --index-url "https://download.pytorch.org/whl/$CudaIndex"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA wheel installation failed." }
    Write-Host "[Setup] Installing requirements-windows.txt binary wheels..." -ForegroundColor Cyan
    & $uvBin pip install --python "$VenvPython" -r "$reqFile"
    if ($LASTEXITCODE -ne 0) { throw "requirements-windows.txt installation failed." }
} else {
    & "$VenvPython" -m pip install --upgrade pip
    & "$VenvPython" -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$CudaIndex"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA wheel installation failed." }
    & "$VenvPython" -m pip install -r "$reqFile"
    if ($LASTEXITCODE -ne 0) { throw "requirements-windows.txt installation failed." }
}

# Sync Meshroom pipeline template if installed inside Meshroom/plugins/mrGenSfM
$MeshroomRoot = Split-Path -Parent (Split-Path -Parent $PluginRoot)
$ShareDir = Join-Path $MeshroomRoot "aliceVision\share\meshroom"
if (Test-Path $ShareDir) {
    Get-ChildItem -Path (Join-Path $PluginRoot "meshroom") -Filter "*.mg" | ForEach-Object {
        Copy-Item $_.FullName -Destination (Join-Path $ShareDir $_.Name) -Force
        Write-Host "[Setup] Synced template into Meshroom: $($_.Name)" -ForegroundColor Cyan
    }
}

Write-Host "[Setup] Verifying Native Windows GPU runtime..." -ForegroundColor Cyan
& "$VenvPython" -c "import torch, torchvision, moderngl, xatlas, trimesh, rembg; print('Python:', __import__('sys').version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
Write-Host ""
Write-Host "[DONE] mrGenSfM Native Windows GPU setup complete! Launch Meshroom.exe to use GenSfM." -ForegroundColor Green
