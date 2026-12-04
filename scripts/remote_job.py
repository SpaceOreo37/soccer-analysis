"""Background jobs on gladiator (the Windows GPU worker) that survive the Mac disconnecting.

    uv run python scripts/remote_job.py start NAME -- SCRIPT [ARGS...]   # pull, launch, return at once
    uv run python scripts/remote_job.py status NAME                      # running? last log lines
    uv run python scripts/remote_job.py fetch NAME                       # copy results to the Mac
    uv run python scripts/remote_job.py list                             # all jobs on the PC

Example (full SoccerTrack v2 evaluation with tiling):
    uv run python scripts/remote_job.py start eval-all -- scripts/evaluate_mot.py --gt-dir data/soccertrack-v2/mot --frame-base 0 --tag all

How it survives disconnects: Windows OpenSSH kills everything started inside an SSH session
when the session ends. So `start` asks Windows' management service (WMI, Win32_Process.Create)
to launch scripts/job_runner.ps1, which runs the job outside the SSH session, as your user, and
writes outputs/jobs/NAME/{job.json, status.json, stdout.log, stderr.log} on the PC.

`fetch` copies the job's logs plus its results: for evaluate_mot.py the results-*/config-*
files, for run_pipeline.py the run folder; add more with `start --fetch PATTERN`.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from remote_run import DEFAULT_HOST, DEFAULT_REMOTE_REPO, REPO_ROOT, ensure_remote_file, git_pull, run, warn_if_unpushed

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")


def ps(host: str, script: str, check: bool = True) -> str:
    """Run a PowerShell script on the PC (base64-encoded: no quoting problems through ssh + cmd)."""
    full = "$ProgressPreference = 'SilentlyContinue'\n" + script
    encoded = base64.b64encode(full.encode("utf-16-le")).decode()
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host,
                        f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"],
                       text=True, capture_output=True, encoding="utf-8", errors="replace")  # logs can hold non-UTF-8 bytes (Windows console output)
    clean = lambda t: "\n".join(l for l in t.replace("\r", "").splitlines()
                                if not l.startswith(("#< CLIXML", "<Objs")))
    if check and r.returncode != 0:
        sys.exit(f"Remote PowerShell failed (exit {r.returncode}):\n{clean(r.stdout)}\n{clean(r.stderr)}")
    return clean(r.stdout)


def arg_value(args: list[str], flag: str, default: str | None = None) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else default


def default_fetch(script: str, args: list[str]) -> list[str]:
    """Result paths (relative to the repo, may contain *) that `fetch` copies back by default."""
    name = Path(script).name
    if name == "evaluate_mot.py":
        run = arg_value(args, "--run-name") or (
            f"rfdetr-{arg_value(args, '--size', 'medium')}-tiling-{arg_value(args, '--tiling', 'auto')}")
        if not arg_value(args, "--run-name"):
            run += "*"  # evaluate_mot adds -pitch / -<tracker> / -stitch to the default name
        return [f"outputs/eval/*/{run}/results-*", f"outputs/eval/*/{run}/config-*"]
    if name == "run_pipeline.py" and "--source" in args:
        run = arg_value(args, "--run-name") or f"rfdetr-{arg_value(args, '--size', 'medium')}"
        return [f"outputs/runs/{Path(arg_value(args, '--source')).stem}/{run}/*"]
    return []


def start(a: argparse.Namespace) -> None:
    if not a.command or not a.command[0].endswith((".py", ".sh") if a.wsl else ".py"):
        sys.exit("Give the job as: start NAME -- scripts/<script>.py [args...]  (--wsl: .py or .sh)")
    script, args = a.command[0], a.command[1:]
    remote = a.remote_repo
    job_dir = f"{remote}\\outputs\\jobs\\{a.name}"

    warn_if_unpushed()
    if not a.no_pull:
        git_pull(a.host, remote)
    if "--source" in args:  # pipeline jobs: make sure the input video is on the PC
        ensure_remote_file(a.host, remote, Path(arg_value(args, "--source")))
    if "--device" not in args and script.endswith(".py") and Path(script).name != "prepare_detection_data.py":
        args += ["--device", "cuda"]  # the AMD GPU under ROCm (also in WSL)

    job = {
        "name": a.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "repo": remote,
        # --wsl: run inside the WSL training distro (scripts/wsl_job.sh), which uses its own repo
        # clone (/root/soccer-analysis) and .venv; outputs stay in WSL until copied out.
        "python": "wsl.exe" if a.wsl else f"{remote}\\.venv\\Scripts\\python.exe",
        "args": (["-d", a.wsl, "-u", "root", "--", "bash", "-l", "/root/soccer-analysis/scripts/wsl_job.sh", script, *args]
                 if a.wsl else ["-u", script.replace("/", "\\"), *args]),
        "fetch": default_fetch(script, args) + (a.fetch or []),
    }
    job_b64 = base64.b64encode(json.dumps(job, indent=2).encode()).decode()
    out = ps(a.host, f"""
$d = '{job_dir}'
if (Test-Path "$d\\status.json") {{
    $s = Get-Content "$d\\status.json" -Raw | ConvertFrom-Json
    if ($s.state -eq 'running' -and $s.pid -and (Get-Process -Id $s.pid -ErrorAction SilentlyContinue)) {{ 'ALREADY_RUNNING'; exit 0 }}
    if (-not {'$true' if a.force else '$false'}) {{ 'EXISTS'; exit 0 }}
}}
if (Test-Path $d) {{ Remove-Item -Recurse -Force $d }}
New-Item -ItemType Directory -Force $d | Out-Null
[IO.File]::WriteAllText("$d\\job.json", [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{job_b64}')))
'{{"state": "starting"}}' | Set-Content "$d\\status.json"
$cmd = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{remote}\\scripts\\job_runner.ps1" -JobDir "' + $d + '"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cmd; CurrentDirectory = '{remote}' }}
"LAUNCHED return_value=$($r.ReturnValue)"
""")
    if "ALREADY_RUNNING" in out:
        sys.exit(f"Job '{a.name}' is already running. Check it with: status {a.name}")
    if "EXISTS" in out:
        sys.exit(f"Job '{a.name}' already exists (finished or failed). Use another name, or add --force to replace it.")
    if "return_value=0" not in out:
        sys.exit(f"Launch failed:\n{out}")
    print(f"Started '{a.name}' on {a.host}: {script} {' '.join(args)}\n"
          f"Check:  uv run python scripts/remote_job.py status {a.name}\n"
          f"Fetch:  uv run python scripts/remote_job.py fetch {a.name}")


def status(a: argparse.Namespace) -> None:
    d = f"{a.remote_repo}\\outputs\\jobs\\{a.name}"
    print(ps(a.host, f"""
$d = '{d}'
if (-not (Test-Path "$d\\status.json")) {{ "No job named '{a.name}'"; exit 0 }}
$s = Get-Content "$d\\status.json" -Raw | ConvertFrom-Json
$alive = $s.pid -and [bool](Get-Process -Id $s.pid -ErrorAction SilentlyContinue)
$state = $s.state
if ($state -eq 'running' -and -not $alive) {{ $state = 'STOPPED UNEXPECTEDLY (process gone, e.g. PC restarted)' }}
"state:    $state"
"started:  $($s.started)"
if ($s.ended) {{ "ended:    $($s.ended)   exit code: $($s.exit_code)" }}
if ($s.error) {{ "error:    $($s.error)" }}
"now (PC): $((Get-Date).ToString('s'))"
if (Test-Path "$d\\stdout.log") {{ "--- stdout.log (last {a.lines} lines)"; Get-Content "$d\\stdout.log" -Tail {a.lines} }}
if ((Test-Path "$d\\stderr.log") -and ((Get-Item "$d\\stderr.log").Length -gt 0)) {{
  "--- stderr.log (last 5 lines)"; Get-Content "$d\\stderr.log" -Tail 5 }}
"""))


def fetch(a: argparse.Namespace) -> None:
    remote = a.remote_repo
    d = f"{remote}\\outputs\\jobs\\{a.name}"
    listing = ps(a.host, f"""
$repo = '{remote}'
$d = '{d}'
if (-not (Test-Path "$d\\job.json")) {{ "NO_JOB"; exit 0 }}
$job = Get-Content "$d\\job.json" -Raw | ConvertFrom-Json
$patterns = @("outputs\\jobs\\{a.name}\\*") + @($job.fetch)
foreach ($p in $patterns) {{
  Get-ChildItem -Path (Join-Path $repo ($p -replace '/', '\\')) -File -ErrorAction SilentlyContinue |
    ForEach-Object {{ "FILE " + $_.FullName.Substring($repo.Length + 1) }}
}}
""")
    if "NO_JOB" in listing:
        sys.exit(f"No job named '{a.name}' on {a.host}")
    files = sorted({line[5:].strip() for line in listing.splitlines() if line.startswith("FILE ")})
    remote_fwd = remote.replace("\\", "/")
    for rel in files:
        dest = REPO_ROOT / Path(*rel.split("\\"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(["scp", "-q", "-o", "BatchMode=yes", f"{a.host}:{remote_fwd}/{rel.replace(chr(92), '/')}", str(dest)])
    print(f"\nFetched {len(files)} file(s) into {REPO_ROOT / 'outputs'}")
    for rel in files:
        if rel.endswith(".md") and "results-" in rel:
            print(f"\n{(REPO_ROOT / Path(*rel.split(chr(92)))).read_text()}")


def list_jobs(a: argparse.Namespace) -> None:
    print(ps(a.host, f"""
$root = '{a.remote_repo}\\outputs\\jobs'
if (-not (Test-Path $root)) {{ 'No jobs yet'; exit 0 }}
Get-ChildItem $root -Directory | Sort-Object LastWriteTime | ForEach-Object {{
  $s = if (Test-Path "$($_.FullName)\\status.json") {{ Get-Content "$($_.FullName)\\status.json" -Raw | ConvertFrom-Json }}
  "{{0,-24}} {{1,-10}} started {{2}}  ended {{3}}" -f $_.Name, $s.state, $s.started, $s.ended
}}
"""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("start", help="launch a background job")
    p.add_argument("name")
    p.add_argument("--no-pull", action="store_true", help="skip git pull on the PC")
    p.add_argument("--force", action="store_true", help="replace a finished/failed job with the same name")
    p.add_argument("--fetch", action="append", help="extra result path pattern to fetch later (repo-relative)")
    p.add_argument("--wsl", nargs="?", const="rocm", help="run inside this WSL distro (default rocm): training jobs")
    p = sub.add_parser("status", help="show state and the end of the log")
    p.add_argument("name")
    p.add_argument("--lines", type=int, default=15)
    p = sub.add_parser("fetch", help="copy logs + results back to the Mac")
    p.add_argument("name")
    sub.add_parser("list", help="list jobs on the PC")
    # Everything after the first "--" is the job command; split it off ourselves so that options
    # like --force / --no-pull can come before it.
    argv = sys.argv[1:]
    command: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]
    a = parser.parse_args(argv)
    a.command = command
    if getattr(a, "name", None) and not NAME_RE.match(a.name):
        sys.exit("Job names may only use letters, digits, '-', '_' and '.'")
    {"start": start, "status": status, "fetch": fetch, "list": list_jobs}[a.action](a)


if __name__ == "__main__":
    main()
