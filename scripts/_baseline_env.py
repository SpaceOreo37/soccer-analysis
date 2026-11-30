"""Shared helper for scripts that must run in the YOLO baseline environment.

The baseline (Ultralytics YOLO, AGPL-3.0, learning only) lives in its own environment,
third_party/baseline-venv, because it needs supervision <0.28 while the main .venv has >=0.31.
Call ensure_baseline_env() at the very top of such a script, before importing supervision/
ultralytics: if the script was started with any other Python, it re-launches itself with the
baseline Python (same arguments).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_VENV = REPO_ROOT / "third_party" / "baseline-venv"


def ensure_baseline_env(script: str) -> None:
    if Path(sys.prefix).resolve() == BASELINE_VENV.resolve():
        return
    python = BASELINE_VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        sys.exit(f"Baseline environment not found at {BASELINE_VENV}. Run scripts/setup_baseline.sh first.")
    args = [str(python), str(Path(script).resolve()), *sys.argv[1:]]
    if os.name == "nt":
        sys.exit(subprocess.call(args))  # Windows has no real exec(); run as a child, pass the exit code through
    os.execv(str(python), args)  # replace this process with the baseline Python
