"""Background processing jobs on the configured backend: this machine ("local", the default) or
the remote GPU worker ("remote"). Settings: configs/local.toml (see configs/local.example.toml).

    uv run python scripts/jobs.py start NAME -- scripts/run_pipeline.py --source data/clips/x.mp4
    uv run python scripts/jobs.py status NAME
    uv run python scripts/jobs.py fetch NAME          # remote: copy logs + results here
    uv run python scripts/jobs.py list
    uv run python scripts/jobs.py --backend remote start NAME -- scripts/check_gpu.py

`--device` is added automatically for scripts that take it (local: [backend] device, "auto" =
cuda > mps > cpu; remote: [remote] device). WSL training jobs: scripts/remote_job.py --wsl.
"""

from __future__ import annotations

import argparse
import sys

from soccer_analysis.jobs import JobError, get_backend, split_command
from soccer_analysis.settings import ConfigError, load_settings



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["local", "remote"], help="override [backend] mode from the config")
    parser.add_argument("--config", help="settings file (default configs/local.toml)")
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("start", help="launch a background job")
    p.add_argument("name")
    p.add_argument("--force", action="store_true", help="replace a finished/failed job with the same name")
    p.add_argument("--fetch", action="append", help="extra result path pattern to fetch later (repo-relative)")
    p = sub.add_parser("status", help="show state and the end of the log")
    p.add_argument("name")
    p.add_argument("--lines", type=int, default=15)
    p = sub.add_parser("fetch", help="copy logs + results to this machine (remote)")
    p.add_argument("name")
    sub.add_parser("list", help="list jobs")
    argv, command = split_command(sys.argv[1:])
    a = parser.parse_args(argv)
    try:
        backend = get_backend(load_settings(a.config), a.backend)
        if a.action == "start":
            if not command:
                sys.exit("Give the job as: start NAME -- scripts/<script>.py [args...]")
            for note in backend.start(a.name, command[0], command[1:], force=a.force, fetch=a.fetch):
                print(note)
            print(f"Check:  uv run python scripts/jobs.py{' --backend ' + a.backend if a.backend else ''} status {a.name}")
        elif a.action == "status":
            print(backend.status(a.name, a.lines).describe())
        elif a.action == "fetch":
            files = backend.fetch(a.name)
            print(f"{len(files)} file(s):", *[f"  {f}" for f in files], sep="\n")
        else:
            for s in backend.list():
                print(f"{s.name:<24} {s.state:<10} started {s.started}  ended {s.ended}")
    except (JobError, ConfigError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
