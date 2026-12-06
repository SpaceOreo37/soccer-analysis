#!/usr/bin/env bash
# Set up (or refresh) the TRAINING environment in WSL2 on the GPU worker (RX 7900 XTX), ROCm 7.2.1.
#
# Run as root inside the WSL distro "rocm" (Ubuntu 24.04), from the repo clone in WSL:
#   wsl -d rocm -u root -- bash -l /root/soccer-analysis/scripts/setup_wsl_rocm.sh
#
# Why WSL2 at all: AMD's ROCm for *Windows* has no ML training support; ROCm in WSL2 is
# Linux ROCm talking to the normal Windows GPU driver. Pieces (decided 2026-12-03):
#   1. librocdxg ("ROCDXG", AMD): the bridge between Linux ROCm and the Windows driver
#      (/dev/dxg). MIT except one AMD-proprietary binary; allowed as machine-side plumbing
#      like the GPU driver (owner's decision, docs/licensing.md). Checksum-pinned.
#   2. ROCm 7.2.1 runtime libraries from AMD's apt repo (HIP, MIOpen, rocBLAS, hipBLASLt, ...):
#      MIT / BSD / NCSA / Apache-2.0. `--no-install-recommends` keeps out SuiteSparse
#      (LGPL/GPL parts), which hipSOLVER only recommends.
#   3. .venv: everything in uv.lock (incl. the `train` extra) EXCEPT PyPI's torch / torchvision /
#      triton and their NVIDIA CUDA packages, plus AMD's ROCm 7.2.1 Linux wheels.
# The Windows GPU driver is NOT changed (worker: Adrenalin 26.11.2; AMD lists 26.1.1/26.2.2).
# Don't run `uv sync` / `uv run` here (they would swap torch back to PyPI's CUDA build).
set -euo pipefail

ROCM=7.2.1
ROCDXG=1.2.2
ROCDXG_SHA256=28ded1254811192ebace1f76c0227580184af7b27ab2475fb9728295a702d541   # also pinned in ROCm/rocm-cli
UV_VERSION=0.13.10
WHEELS=https://repo.radeon.com/rocm/manylinux/rocm-rel-$ROCM
TORCH=torch-2.9.1%2Brocm$ROCM.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl
TORCHVISION=torchvision-0.24.0%2Brocm$ROCM.gitb919bd0c-cp312-cp312-linux_x86_64.whl
TRITON=triton-3.5.1%2Brocm$ROCM.gita272dfa8-cp312-cp312-linux_x86_64.whl
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CACHE=/root/wheels
export DEBIAN_FRONTEND=noninteractive

echo "[1/6] Ubuntu packages (python, git, ffmpeg, compiler for triton's launcher stubs)"
apt-get update -qq
apt-get install -y -qq python3.12-venv git wget ca-certificates build-essential ffmpeg libgl1 libglib2.0-0 >/dev/null

echo "[2/6] librocdxg $ROCDXG (WSL bridge)"
mkdir -p "$CACHE" && cd "$CACHE"
if ! dpkg -s rocdxg-roct 2>/dev/null | grep -q "Version: $ROCDXG"; then
  wget -q -N "https://github.com/ROCm/librocdxg/releases/download/v$ROCDXG/rocdxg-roct_${ROCDXG}_amd64.deb"
  echo "$ROCDXG_SHA256  rocdxg-roct_${ROCDXG}_amd64.deb" | sha256sum -c -
  apt-get install -y -qq "./rocdxg-roct_${ROCDXG}_amd64.deb" >/dev/null
fi

echo "[3/6] ROCm $ROCM runtime libraries (AMD apt repo)"
if ! dpkg -s amdgpu-install >/dev/null 2>&1; then
  wget -q -N "https://repo.radeon.com/amdgpu-install/$ROCM/ubuntu/noble/amdgpu-install_${ROCM}.70201-1_all.deb"
  apt-get install -y -qq "./amdgpu-install_${ROCM}.70201-1_all.deb" >/dev/null
  apt-get update -qq
fi
apt-get install -y -qq --no-install-recommends \
  hip-runtime-amd miopen-hip hipblas hipblaslt hipfft hiprand hipsolver hipsparse hipsparselt rccl rocblas rocsolver >/dev/null
# The librocdxg package creates a real /opt/rocm/lib folder, so ROCm's usual /opt/rocm ->
# /opt/rocm-$ROCM link can't be made: point the loader at the versioned folder directly.
echo "/opt/rocm-$ROCM/lib" > /etc/ld.so.conf.d/rocm-$ROCM.conf
ldconfig
# ROCm releases before 7.13 only look for the WSL GPU when HSA_ENABLE_DXG_DETECTION is set.
cat > /etc/profile.d/rocm-wsl.sh <<EOF
export HSA_ENABLE_DXG_DETECTION=1
export ROCM_PATH=/opt/rocm-$ROCM
export PATH="/opt/rocm-$ROCM/bin:\$HOME/.local/bin:\$PATH"
EOF
. /etc/profile.d/rocm-wsl.sh

echo "[4/6] uv $UV_VERSION"
if ! uv --version 2>/dev/null | grep -q "$UV_VERSION"; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh >/dev/null
fi

echo "[5/6] .venv: uv.lock (+train extra) without PyPI torch/CUDA, then AMD ROCm wheels"
cd "$REPO"
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv export --frozen --no-hashes --no-header --no-emit-project --extra train \
  | grep -vE '^(torch|torchvision|triton)==|^(nvidia-|cuda-)' > /tmp/req-wsl.txt
# --no-deps: the export already pins every package; resolving again would pull PyPI's torch back in.
uv pip install -q --python .venv/bin/python --no-deps -r /tmp/req-wsl.txt
for w in $TORCH $TORCHVISION $TRITON; do (cd "$CACHE" && wget -q -nc "$WHEELS/$w"); done
uv pip install -q --python .venv/bin/python --no-deps \
  "$CACHE/${TORCH//%2B/+}" "$CACHE/${TORCHVISION//%2B/+}" "$CACHE/${TRITON//%2B/+}"
uv pip install -q --python .venv/bin/python --no-deps -e .

echo "[6/6] Verify"
.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "| HIP", torch.version.hip, "| GPU available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(f"  device {i}:", torch.cuda.get_device_name(i))
if torch.cuda.is_available():
    x = torch.randn(2048, 2048, device="cuda")
    print("  matmul check:", float((x @ x).sum().item()) == float((x @ x).sum().item()))
PY
