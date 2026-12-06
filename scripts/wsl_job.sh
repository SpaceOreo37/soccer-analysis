#!/usr/bin/env bash
# Runs one job inside the WSL training distro (started by scripts/remote_job.py start --wsl,
# through scripts/job_runner.ps1 -> wsl.exe). Pulls the repo clone in WSL, sets the ROCm
# environment, then runs the given .py with the WSL .venv or the given .sh with bash.
# WIN_REPO (set by remote_job.py) = the Windows repo clone seen from WSL (/mnt/<drive>/...).
set -eo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
export WIN_REPO
cd "$REPO"
git pull -q --ff-only
. /etc/profile.d/rocm-wsl.sh
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
script=$1; shift
case "$script" in
  *.py) exec .venv/bin/python -u "$script" "$@" ;;
  *.sh) exec bash "$script" "$@" ;;
  *) echo "wsl_job.sh: expected a .py or .sh script, got $script" >&2; exit 2 ;;
esac
