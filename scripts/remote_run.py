"""Run a short pipeline job on the remote GPU worker and wait for it (long jobs: remote_job.py).

    uv run python scripts/remote_run.py --source data/clips/2e57b9_0_20s.mp4
    uv run python scripts/remote_run.py --source data/clips/2e57b9_0_20s.mp4 --size large --stages detect,track

Steps:
  1. warn if local commits/changes aren't pushed: the worker runs the code that is on GitHub
  2. `git pull --ff-only` on the worker; stop if uv.lock changed (re-run setup_windows_rocm.ps1 there)
  3. copy the input video to the worker if it's missing or a different size (videos aren't in git)
  4. run scripts/run_pipeline.py there with its ROCm .venv ([remote] device, default cuda)
  5. copy the run folder back to outputs/runs/<clip>/<run-name>/ here

The worker's SSH host and repo path come from configs/local.toml ([remote]; template:
configs/local.example.toml). Key-based login only; never stores or prints passwords/tokens.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from soccer_analysis.jobs import JobError, RemoteBackend, run, unpushed_warnings
from soccer_analysis.settings import REPO_ROOT, ConfigError, load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="video inside this repo, e.g. data/clips/x.mp4")
    parser.add_argument("--size", default="medium", help="RF-DETR size (default medium)")
    parser.add_argument("--stages", default="detect,track,render")
    parser.add_argument("--run-name", help="default: rfdetr-<size>-remote")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", help="default: [remote] device from the config ('cuda' = the AMD GPU under ROCm)")
    parser.add_argument("--config", help="settings file (default configs/local.toml)")
    parser.add_argument("--no-pull", action="store_true", help="skip git pull on the worker")
    args = parser.parse_args()

    try:
        b = RemoteBackend(load_settings(args.config))
        source = args.source.resolve()
        run_name = args.run_name or f"rfdetr-{args.size}-remote"
        for w in unpushed_warnings():
            print(w)
        if not args.no_pull:
            b.git_pull()
        win_rel = b.ensure_file(source)
    except (JobError, ConfigError) as e:
        sys.exit(str(e))

    job = (f"cd /d {b.repo} && set PYTHONWARNINGS=ignore&& .venv\\Scripts\\python.exe scripts\\run_pipeline.py "
           f"--source {win_rel} --size {args.size} --stages {args.stages} --run-name {run_name} "
           f"--device {args.device or b.cfg.device}"
           + (f" --max-frames {args.max_frames}" if args.max_frames else ""))
    result = b.ssh(job, check=False)
    if result.returncode != 0:
        sys.exit(f"Remote job failed (exit code {result.returncode}). Nothing copied back.")

    local_run = REPO_ROOT / "outputs" / "runs" / source.stem / run_name
    local_run.parent.mkdir(parents=True, exist_ok=True)
    if local_run.exists():
        shutil.rmtree(local_run)  # replace the previous copy of this run
    run(["scp", "-o", "BatchMode=yes", "-r", f"{b.host}:{b.repo_fwd}/outputs/runs/{source.stem}/{run_name}",
         str(local_run)])
    print(f"\nCopied back to {local_run}")


if __name__ == "__main__":
    main()
