"""Run a pipeline job on the Windows/AMD GPU worker ("gladiator") from the Mac.

    uv run python scripts/remote_run.py --source data/clips/2e57b9_0_20s.mp4
    uv run python scripts/remote_run.py --source data/clips/2e57b9_0_20s.mp4 --size large --stages detect,track

Steps:
  1. warn if local commits/changes aren't pushed: the PC runs the code that is on GitHub
  2. `git pull --ff-only` on the PC; stop if uv.lock changed (re-run setup_windows_rocm.ps1 there)
  3. copy the input video to the PC if it's missing or a different size (videos aren't in git)
  4. run scripts/run_pipeline.py on the PC with its ROCm .venv (--device cuda = the AMD GPU)
  5. copy the run folder back to outputs/runs/<clip>/<run-name>/ on the Mac

Uses plain `ssh`/`scp` with the `gladiator` host alias from ~/.ssh/config (key-based login).
Never stores or prints passwords/tokens.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "gladiator"
DEFAULT_REMOTE_REPO = r"D:\dev\soccer-analysis"


def run(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture, encoding="utf-8", errors="replace")


def ssh(host: str, command: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    """Run a cmd.exe command line on the Windows host (BatchMode: fail instead of asking for a password)."""
    return run(["ssh", "-o", "BatchMode=yes", host, command], check=check, capture=capture)


def local_git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], text=True, capture_output=True).stdout.strip()


def warn_if_unpushed() -> None:
    dirty = [line for line in local_git("status", "--porcelain").splitlines()
             if line[3:].startswith(("src/", "scripts/", "pyproject.toml", "uv.lock"))]
    ahead = local_git("rev-list", "--count", "@{u}..HEAD")
    if dirty:
        print("WARNING: uncommitted changes in code files won't be on the PC:\n  " + "\n  ".join(dirty))
    if ahead not in ("", "0"):
        print(f"WARNING: {ahead} local commit(s) not pushed; the PC will run the GitHub version. Run `git push`.")


def git_pull(host: str, remote: str) -> None:
    """`git pull --ff-only` on the PC; stop if dependencies changed (the ROCm env must be rebuilt)."""
    before = ssh(host, f"cd /d {remote} && git rev-parse HEAD", capture=True).stdout.strip()
    ssh(host, f"cd /d {remote} && git pull --ff-only")
    changed = ssh(host, f"cd /d {remote} && git diff --name-only {before} HEAD", capture=True).stdout.split()
    if "uv.lock" in changed or "pyproject.toml" in changed:
        sys.exit("Dependencies changed. On the PC, run:\n"
                 f"  ssh {host} \"powershell -ExecutionPolicy Bypass -File {remote}\\scripts\\setup_windows_rocm.ps1\"\n"
                 "then start this job again (with --no-pull).")


def ensure_remote_file(host: str, remote: str, source: Path) -> str:
    """Copy a repo file (e.g. a video in data/, not in git) to the same path on the PC if missing or
    a different size. Returns its Windows-style relative path."""
    source = source.resolve()
    if not source.is_relative_to(REPO_ROOT):
        sys.exit(f"{source} must be inside this repo (e.g. data/clips/...), so it has the same path on the PC")
    rel = source.relative_to(REPO_ROOT)
    win_rel = str(rel).replace("/", "\\")
    size_cmd = f'cd /d {remote} && if exist {win_rel} (for %I in ({win_rel}) do @echo %~zI) else (echo MISSING)'
    if ssh(host, size_cmd, capture=True).stdout.strip() != str(source.stat().st_size):
        parent = str(rel.parent).replace("/", "\\")  # take the parent of the POSIX path, then convert
        ssh(host, f"cd /d {remote} && if not exist {parent} mkdir {parent}")
        run(["scp", "-o", "BatchMode=yes", str(source), f"{host}:{remote.replace(chr(92), '/')}/{rel.as_posix()}"])
    else:
        print(f"Already on {host}: {win_rel}")
    return win_rel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="video inside this repo, e.g. data/clips/x.mp4")
    parser.add_argument("--size", default="medium", help="RF-DETR size (default medium)")
    parser.add_argument("--stages", default="detect,track,render")
    parser.add_argument("--run-name", help="default: rfdetr-<size>-<host>")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", default="cuda", help="'cuda' = the AMD GPU under ROCm")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO)
    parser.add_argument("--no-pull", action="store_true", help="skip git pull on the PC")
    args = parser.parse_args()

    source = args.source.resolve()
    remote = args.remote_repo
    remote_fwd = remote.replace("\\", "/")  # scp wants D:/dev/...
    run_name = args.run_name or f"rfdetr-{args.size}-{args.host}"

    warn_if_unpushed()
    if not args.no_pull:
        git_pull(args.host, remote)
    win_rel = ensure_remote_file(args.host, remote, source)

    job = (f"cd /d {remote} && set PYTHONWARNINGS=ignore&& .venv\\Scripts\\python.exe scripts\\run_pipeline.py "
           f"--source {win_rel} --size {args.size} --stages {args.stages} --run-name {run_name} --device {args.device}"
           + (f" --max-frames {args.max_frames}" if args.max_frames else ""))
    result = ssh(args.host, job, check=False)
    if result.returncode != 0:
        sys.exit(f"Remote job failed (exit code {result.returncode}). Nothing copied back.")

    local_run = REPO_ROOT / "outputs" / "runs" / source.stem / run_name
    local_run.parent.mkdir(parents=True, exist_ok=True)
    if local_run.exists():
        shutil.rmtree(local_run)  # replace the previous copy of this run
    run(["scp", "-o", "BatchMode=yes", "-r", f"{args.host}:{remote_fwd}/outputs/runs/{source.stem}/{run_name}",
         str(local_run)])
    print(f"\nCopied back to {local_run}")


if __name__ == "__main__":
    main()
