# Set up (or refresh) the main environment on the Windows/AMD PC with AMD's ROCm PyTorch.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_rocm.ps1
#
# Why not just `uv sync`? uv.lock pins PyPI's torch, which has no AMD GPU support on Windows.
# AMD publishes its own torch/torchvision wheels (Python 3.12 only), and they depend on a
# `rocm` package that works out its dependencies on the target machine at install time, so it
# can't go into the shared lock file. Instead:
#   1. install everything from uv.lock EXCEPT torch/torchvision (exact locked versions)
#   2. install AMD's ROCm SDK + torch/torchvision wheels into the same .venv
# Afterwards, run jobs with .venv\Scripts\python.exe. Don't use `uv run` / plain `uv sync` on
# this machine: they would re-sync to PyPI's torch. Re-run this script after `git pull` if
# uv.lock changed.
#
# Source: AMD "PyTorch via PIP installation" (Radeon, Windows), release 7.2.1. AMD's docs
# require Adrenalin driver 26.2.2 for this release; newer drivers worked here (see CLAUDE.md).

param(
    [string]$RocmRelease = "7.2.1",
    [string]$Repo = (Split-Path $PSScriptRoot -Parent)   # default: the repo this script lives in
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:UV_LINK_MODE = "copy"   # uv cache (C:) and repo (D:) are on different drives: no hardlinks

$repo = (Resolve-Path $Repo).Path
Set-Location $repo
$base = "https://repo.radeon.com/rocm/windows/rocm-rel-$RocmRelease"
$python = Join-Path $repo ".venv\Scripts\python.exe"

$driver = Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' -ErrorAction SilentlyContinue |
    ForEach-Object { (Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue).RadeonSoftwareVersion } |
    Where-Object { $_ } | Select-Object -First 1
Write-Host "AMD Adrenalin driver: $driver (AMD docs for ROCm $RocmRelease ask for 26.2.2)"

Write-Host "`n[1/3] uv.lock packages except torch/torchvision"
uv sync --locked --inexact --no-install-package torch --no-install-package torchvision
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }

Write-Host "`n[2/3] AMD ROCm $RocmRelease SDK + PyTorch wheels"
uv pip install --python $python `
    "$base/rocm_sdk_core-$RocmRelease-py3-none-win_amd64.whl" `
    "$base/rocm_sdk_devel-$RocmRelease-py3-none-win_amd64.whl" `
    "$base/rocm_sdk_libraries_custom-$RocmRelease-py3-none-win_amd64.whl" `
    "$base/rocm-$RocmRelease.tar.gz" `
    "$base/torch-2.9.1%2Brocm$RocmRelease-cp312-cp312-win_amd64.whl" `
    "$base/torchvision-0.24.1%2Brocm$RocmRelease-cp312-cp312-win_amd64.whl"
if ($LASTEXITCODE -ne 0) { throw "AMD wheel install failed" }

Write-Host "`n[3/3] Verify"
& $python -c "import torch; print('torch', torch.__version__, '| HIP', torch.version.hip, '| GPU available:', torch.cuda.is_available()); [print(f'  device {i}:', torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
if ($LASTEXITCODE -ne 0) { throw "torch import failed" }
uv pip check --python $python
