<#
.SYNOPSIS
    Packages mrGenSfM into a self-contained Windows GitHub Release Zip (matching mrSegmentation format)
    that end-users can extract directly into Meshroom-2025.1.0\plugins\mrGenSfM\ without running pip.
#>
param(
    [ValidateSet("lite-cpu", "full-gpu")]
    [string]$Variant = "full-gpu",
    [string]$Version = "5.0.0",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$PluginRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $OutputDir) {
    $OutputDir = Join-Path $PluginRoot "dist"
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null

$ZipName = "mrGenSfM-v$Version-win64-$Variant.zip"
$ZipPath = Join-Path $OutputDir $ZipName
$StageRoot = Join-Path $env:TEMP ("stage_mrgensfm_" + [guid]::NewGuid().ToString("N"))
$StagePlugin = Join-Path $StageRoot "mrGenSfM"

Write-Host "[Package] Staging mrGenSfM ($Variant) into $StagePlugin..." -ForegroundColor Cyan
New-Item -ItemType Directory -Path $StagePlugin -Force | Out-Null

$IncludeDirs = @("meshroom", "gensfm_core", "gensfm_native", "scripts", "venv")
if ($Variant -eq "lite-cpu" -and (Test-Path (Join-Path $PluginRoot "models\gensfm_lite_v1"))) {
    $IncludeDirs += "models\gensfm_lite_v1"
}

foreach ($rel in $IncludeDirs) {
    $src = Join-Path $PluginRoot $rel
    if (Test-Path $src) {
        $dst = Join-Path $StagePlugin $rel
        robocopy $src $dst /E /XD __pycache__ .pytest_cache /XF *.pyc /NFL /NDL /NJH /NJS | Out-Null
    }
}

foreach ($f in @("README.md", "LICENSE", "pyproject.toml", "config.json", ".env.example", "requirements-lite.txt", "requirements-gpu.txt", "setup_windows.bat", "setup_windows.ps1")) {
    $srcFile = Join-Path $PluginRoot $f
    if (Test-Path $srcFile) {
        Copy-Item $srcFile -Destination (Join-Path $StagePlugin $f) -Force
    }
}

if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Write-Host "[Package] Compressing release archive: $ZipPath" -ForegroundColor Cyan
Compress-Archive -Path $StagePlugin -DestinationPath $ZipPath -CompressionLevel Optimal
Remove-Item -Recurse -Force $StageRoot

$sizeMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
Write-Host "[Package] Created $ZipPath ($sizeMB MB)" -ForegroundColor Green
