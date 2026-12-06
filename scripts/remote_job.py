"""Background jobs on the remote GPU worker that survive this machine disconnecting.

    uv run python scripts/remote_job.py start NAME -- SCRIPT [ARGS...]   # pull, launch, return at once
    uv run python scripts/remote_job.py status NAME                      # running? last log lines
    uv run python scripts/remote_job.py fetch NAME                       # copy results here
    uv run python scripts/remote_job.py list                             # all jobs on the worker
    uv run python scripts/remote_job.py start NAME --wsl --no-pull -- scripts/train_soccertrack.sh NAME 30

Example (full SoccerTrack v2 evaluation with tiling):
    uv run python scripts/remote_job.py start eval-all -- scripts/evaluate_mot.py --gt-dir data/soccertrack-v2/mot --frame-base 0 --tag all

The worker (SSH host, repo path, WSL distro) comes from configs/local.toml ([remote]; template:
configs/local.example.toml). Same as `scripts/jobs.py --backend remote`, plus --wsl / --no-pull.

How it survives disconnects: Windows OpenSSH kills everything started inside an SSH session
when the session ends. So `start` asks Windows' management service (WMI, Win32_Process.Create)
to launch scripts/job_runner.ps1, which runs the job outside the SSH session, as your user, and
writes outputs/jobs/NAME/{job.json, status.json, stdout.log, stderr.log} on the worker.

`fetch` copies the job's logs plus its results: for evaluate_mot.py the results-*/config-*
files, for run_pipeline.py the run folder; add more with `start --fetch PATTERN`.
"""

from __future__ import annotations

import argparse
import sys

from soccer_analysis.jobs import JobError, RemoteBackend, split_command
from soccer_analysis.settings import ConfigError, load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="settings file (default configs/local.toml)")
    parser.add_argument("--host", help="override [remote] host")
    parser.add_argument("--remote-repo", help="override [remote] repo")
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("start", help="launch a background job")
    p.add_argument("name")
    p.add_argument("--no-pull", action="store_true", help="skip git pull on the worker")
    p.add_argument("--force", action="store_true", help="replace a finished/failed job with the same name")
    p.add_argument("--fetch", action="append", help="extra result path pattern to fetch later (repo-relative)")
    p.add_argument("--wsl", nargs="?", const="", help="run inside the WSL distro ([remote] wsl_distro, or this one): training jobs")
    p = sub.add_parser("status", help="show state and the end of the log")
    p.add_argument("name")
    p.add_argument("--lines", type=int, default=15)
    p = sub.add_parser("fetch", help="copy logs + results back")
    p.add_argument("name")
    sub.add_parser("list", help="list jobs on the worker")
    argv, command = split_command(sys.argv[1:])
    a = parser.parse_args(argv)
    try:
        settings = load_settings(a.config)
        if a.host:
            settings.remote.host = a.host
        if a.remote_repo:
            settings.remote.repo = a.remote_repo
        b = RemoteBackend(settings)
        if a.action == "start":
            if not command:
                sys.exit("Give the job as: start NAME -- scripts/<script>.py [args...]  (--wsl: .py or .sh)")
            wsl = (a.wsl or settings.remote.wsl_distro) if a.wsl is not None else None
            for note in b.start(a.name, command[0], command[1:], force=a.force, fetch=a.fetch, wsl=wsl, pull=not a.no_pull):
                print(note)
            print(f"Check:  uv run python scripts/remote_job.py status {a.name}\n"
                  f"Fetch:  uv run python scripts/remote_job.py fetch {a.name}")
        elif a.action == "status":
            print(b.status(a.name, a.lines).describe())
        elif a.action == "fetch":
            files = b.fetch(a.name)
            print(f"\nFetched {len(files)} file(s)")
            for f in files:
                if f.suffix == ".md" and f.name.startswith("results-"):
                    print(f"\n{f.read_text()}")
        else:
            for s in b.list():
                print(f"{s.name:<24} {s.state:<10} started {s.started}  ended {s.ended}")
    except (JobError, ConfigError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
