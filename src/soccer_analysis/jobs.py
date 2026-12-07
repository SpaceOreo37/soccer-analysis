"""Background processing jobs, on this machine ("local") or on the SSH GPU worker ("remote").

Both backends have the same interface and the same job folder layout, so the CLIs
(scripts/jobs.py, scripts/remote_job.py) and the web app don't care where a job runs:

    backend = get_backend(settings)            # settings.backend: "local" (default) or "remote"
    backend.start(name, "scripts/run_pipeline.py", ["--source", "data/clips/x.mp4"])
    backend.status(name)  -> JobStatus(state, started, ended, exit_code, error, log_tail, ...)
    backend.fetch(name)   -> local paths of the logs + results (remote: copied back over scp)
    backend.list()        -> [JobStatus, ...]

Job folder: outputs/jobs/NAME/{job.json, status.json, stdout.log, stderr.log}.
States: starting -> running -> finished | failed; "stopped" = the process vanished (machine
restarted, killed); "missing" = no such job.

- local: `python -m soccer_analysis.job_runner <job dir>` is started in its own session, so it
  keeps running if the caller (a terminal, the web API) exits.
- remote: a Windows PC reached with ssh/scp (key login, BatchMode: never asks for a password).
  Windows OpenSSH kills everything started inside an SSH session when it closes, so jobs are
  launched through WMI (Win32_Process.Create) running scripts/job_runner.ps1. The PC runs the
  code that is on GitHub (`git pull --ff-only` first). Host and paths come from
  configs/local.toml (see settings.py); nothing machine-specific is in this file.
Never stores or prints passwords or tokens.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from soccer_analysis.settings import REPO_ROOT, Settings, load_settings, resolve_device

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
JOBS_DIR = REPO_ROOT / "outputs" / "jobs"
# Scripts that take --device (it's added automatically when missing).
DEVICE_SCRIPTS = {"run_pipeline.py", "analyse_video.py", "evaluate_mot.py", "extract_appearance.py", "train_detector.py", "check_gpu.py"}


class JobError(RuntimeError):
    """A job can't be started/read; the message says why and what to do."""


class WorkerUnreachable(JobError):
    """The remote worker can't be reached over SSH (asleep, switched off, or off the network)."""


UNREACHABLE = ("Can't reach the GPU PC. It's probably asleep or switched off (or not connected to the "
               "network/Tailscale). Wake it up (move the mouse or press a key on it), then try again. "
               "A job that had already started keeps running on the PC.")


@dataclass
class JobStatus:
    name: str
    backend: str
    state: str                     # missing | starting | running | finished | failed | stopped
    started: str | None = None
    ended: str | None = None
    exit_code: int | None = None
    error: str | None = None
    log_tail: list[str] = field(default_factory=list)   # last lines of stdout.log
    err_tail: list[str] = field(default_factory=list)   # last lines of stderr.log

    @property
    def active(self) -> bool:
        return self.state in ("starting", "running")

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self, lines: int | None = None) -> str:
        out = [f"state:    {self.state}"]
        if self.started:
            out.append(f"started:  {self.started}")
        if self.ended:
            out.append(f"ended:    {self.ended}   exit code: {self.exit_code}")
        if self.error:
            out.append(f"error:    {self.error}")
        if self.log_tail:
            tail = self.log_tail[-lines:] if lines else self.log_tail
            out += [f"--- stdout.log (last {len(tail)} lines)", *tail]
        if self.err_tail:
            out += ["--- stderr.log (last 5 lines)", *self.err_tail[-5:]]
        return "\n".join(out)


def check_name(name: str) -> None:
    if not NAME_RE.match(name):
        raise JobError("Job names may only use letters, digits, '-', '_' and '.' (max 60)")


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
    if name == "analyse_video.py" and arg_value(args, "--name"):
        return [f"outputs/analyses/{arg_value(args, '--name')}/*"]
    if name == "run_pipeline.py" and "--source" in args:
        run = arg_value(args, "--run-name") or f"rfdetr-{arg_value(args, '--size', 'medium')}"
        return [f"outputs/runs/{Path(arg_value(args, '--source')).stem}/{run}/*"]
    return []


def split_command(argv: list[str]) -> tuple[list[str], list[str]]:
    """CLI helper: everything after the first "--" is the job command (so options can come before it)."""
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def _tail(path: Path, n: int) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(f.tell() - 64_000, 0))
        text = f.read().decode("utf-8", errors="replace")
    # progress bars write \r without \n: keep only what's visible last on each line
    return [line.split("\r")[-1] for line in text.splitlines()][-n:]


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# --------------------------------------------------------------------------------------- local
class LocalBackend:
    name = "local"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()

    def job_dir(self, name: str) -> Path:
        return JOBS_DIR / name

    def start(self, name: str, script: str, args: list[str], *, force: bool = False,
              fetch: list[str] | None = None) -> list[str]:
        check_name(name)
        if not (REPO_ROOT / script).exists() or not script.endswith(".py"):
            raise JobError(f"No such script in the repo: {script} (give scripts/<name>.py)")
        current = self.status(name)
        if current.active:
            raise JobError(f"Job '{name}' is already running.")
        if current.state != "missing" and not force:
            raise JobError(f"Job '{name}' already exists ({current.state}). Use another name, or force to replace it.")
        d = self.job_dir(name)
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        args = list(args)
        if Path(script).name in DEVICE_SCRIPTS and "--device" not in args:
            args += ["--device", resolve_device(self.settings.device)]
        job = {"name": name, "created": datetime.now().isoformat(timespec="seconds"), "backend": "local",
               "repo": str(REPO_ROOT), "python": sys.executable, "args": ["-u", script, *args],
               "fetch": default_fetch(script, args) + (fetch or [])}
        (d / "job.json").write_text(json.dumps(job, indent=2) + "\n")
        p = subprocess.Popen([sys.executable, "-m", "soccer_analysis.job_runner", str(d)], cwd=REPO_ROOT,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)  # own session: survives the caller exiting
        (d / "status.json").write_text(json.dumps({"state": "starting", "runner_pid": p.pid}) + "\n")
        return [f"Started '{name}' locally: {script} {' '.join(args)}"]

    def status(self, name: str, lines: int = 15) -> JobStatus:
        check_name(name)
        d = self.job_dir(name)
        try:
            s = json.loads((d / "status.json").read_text(encoding="utf-8-sig"))  # PowerShell may add a BOM
        except (FileNotFoundError, json.JSONDecodeError):
            return JobStatus(name, self.name, "missing")
        state = s.get("state", "missing")
        if state == "starting" and not _pid_alive(s.get("runner_pid")):
            state = "stopped"
        if state == "running" and not _pid_alive(s.get("pid")):
            state, s["error"] = "stopped", "process gone (machine restarted or killed)"
        return JobStatus(name, self.name, state, s.get("started"), s.get("ended"), s.get("exit_code"),
                         s.get("error"), _tail(d / "stdout.log", lines), _tail(d / "stderr.log", 5))

    def fetch(self, name: str) -> list[Path]:
        """Nothing to copy: results are already on this machine. Returns the job's files."""
        d = self.job_dir(name)
        if not (d / "job.json").exists():
            raise JobError(f"No job named '{name}'")
        job = json.loads((d / "job.json").read_text())
        files = sorted(p for p in d.iterdir() if p.is_file())
        for pattern in job.get("fetch", []):
            files += sorted(p for p in REPO_ROOT.glob(pattern) if p.is_file())
        return files

    def list(self) -> list[JobStatus]:
        if not JOBS_DIR.exists():
            return []
        def is_local(d: Path) -> bool:  # outputs/jobs also holds copies of fetched remote jobs
            try:
                return json.loads((d / "job.json").read_text(encoding="utf-8-sig")).get("backend") == "local"
            except (FileNotFoundError, json.JSONDecodeError):
                return False
        dirs = sorted((d for d in JOBS_DIR.iterdir() if is_local(d)), key=lambda d: d.stat().st_mtime)
        return [self.status(d.name, lines=0) for d in dirs]


# -------------------------------------------------------------------------------------- remote
def run(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture, encoding="utf-8", errors="replace")


def _local_git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], text=True, capture_output=True).stdout.strip()


def unpushed_warnings() -> list[str]:
    """The worker runs the code on GitHub: warn about local code changes it won't have."""
    dirty = [line for line in _local_git("status", "--porcelain").splitlines()
             if line[3:].startswith(("src/", "scripts/", "pyproject.toml", "uv.lock"))]
    ahead = _local_git("rev-list", "--count", "@{u}..HEAD")
    out = []
    if dirty:
        out.append("WARNING: uncommitted changes in code files won't be on the worker:\n  " + "\n  ".join(dirty))
    if ahead not in ("", "0"):
        out.append(f"WARNING: {ahead} local commit(s) not pushed; the worker will run the GitHub version. Run `git push`.")
    return out


class RemoteBackend:
    """Jobs on a Windows GPU worker over SSH (see the module docstring)."""

    name = "remote"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self.cfg = self.settings.remote
        self.cfg.check()
        self.host = self.cfg.target
        self.repo = self.cfg.repo.rstrip("\\")
        self.repo_fwd = self.repo.replace("\\", "/")  # scp wants forward slashes

    # -- plumbing
    def ssh(self, command: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
        """Run a cmd.exe command line on the worker."""
        r = run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.host, command], check=False, capture=capture)
        if r.returncode == 255:   # ssh's own failure (no connection), not the command's
            raise WorkerUnreachable(UNREACHABLE)
        if check and r.returncode != 0:
            raise JobError(f"Command on the worker failed (exit {r.returncode}): {command}")
        return r

    def reachable(self, timeout: int = 6) -> bool:
        """Quick check: can we log in to the worker right now? (False when it's asleep or off.)"""
        try:
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout}", self.host, "exit"],
                               capture_output=True, timeout=timeout + 5)
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0

    def ps(self, script: str, check: bool = True) -> str:
        """Run a PowerShell script on the worker (base64-encoded: no quoting problems through ssh + cmd)."""
        full = "$ProgressPreference = 'SilentlyContinue'\n" + script
        encoded = base64.b64encode(full.encode("utf-16-le")).decode()
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.host,
                            f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"],
                           text=True, capture_output=True, encoding="utf-8", errors="replace")
        clean = "\n".join(line for line in (r.stdout + "\n" + r.stderr).replace("\r", "").splitlines()
                          if not line.startswith(("#< CLIXML", "<Objs")))
        if check and r.returncode != 0:
            if r.returncode == 255:
                raise WorkerUnreachable(UNREACHABLE)
            raise JobError(f"Remote PowerShell failed (exit {r.returncode}):\n{clean}")
        return "\n".join(line for line in r.stdout.replace("\r", "").splitlines()
                         if not line.startswith(("#< CLIXML", "<Objs")))

    def scp_from(self, rel: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._scp(["-q", f"{self.host}:{self.repo_fwd}/{rel.replace(chr(92), '/')}", str(dest)])

    def _scp(self, args: list[str]) -> None:
        r = run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *args], check=False)
        if r.returncode != 0:
            if not self.reachable():
                raise WorkerUnreachable(UNREACHABLE)
            raise JobError(f"Copying failed (scp exit {r.returncode}): {' '.join(args)}")

    def git_pull(self) -> None:
        """`git pull --ff-only` on the worker; stop if dependencies changed (its ROCm env must be rebuilt)."""
        before = self.ssh(f"cd /d {self.repo} && git rev-parse HEAD", capture=True).stdout.strip()
        self.ssh(f"cd /d {self.repo} && git pull --ff-only")
        changed = self.ssh(f"cd /d {self.repo} && git diff --name-only {before} HEAD", capture=True).stdout.split()
        if "uv.lock" in changed or "pyproject.toml" in changed:
            raise JobError("Dependencies changed. On the worker, run:\n"
                           f"  ssh {self.host} \"powershell -ExecutionPolicy Bypass -File {self.repo}\\scripts\\setup_windows_rocm.ps1\"\n"
                           "then start the job again without pulling (--no-pull).")

    def ensure_file(self, source: Path) -> str:
        """Copy a repo file (e.g. a video in data/, not in git) to the same path on the worker if it's
        missing or a different size. Returns its Windows-style relative path."""
        source = source.resolve()
        if not source.is_relative_to(REPO_ROOT):
            raise JobError(f"{source} must be inside this repo (e.g. data/clips/...), so it has the same path on the worker")
        rel = source.relative_to(REPO_ROOT)
        win_rel = str(rel).replace("/", "\\")
        size_cmd = f'cd /d {self.repo} && if exist {win_rel} (for %I in ({win_rel}) do @echo %~zI) else (echo MISSING)'
        if self.ssh(size_cmd, capture=True).stdout.strip() != str(source.stat().st_size):
            parent = str(rel.parent).replace("/", "\\")
            self.ssh(f"cd /d {self.repo} && if not exist {parent} mkdir {parent}")
            self._scp([str(source), f"{self.host}:{self.repo_fwd}/{rel.as_posix()}"])
        else:
            print(f"Already on the worker: {win_rel}")
        return win_rel

    def job_dir(self, name: str) -> str:
        return f"{self.repo}\\outputs\\jobs\\{name}"

    # -- the job interface
    def start(self, name: str, script: str, args: list[str], *, force: bool = False,
              fetch: list[str] | None = None, wsl: str | None = None, pull: bool = True) -> list[str]:
        """wsl: run inside this WSL distro (training jobs; .py or .sh) instead of the Windows .venv."""
        check_name(name)
        if not script.endswith((".py", ".sh") if wsl else ".py"):
            raise JobError("Give the job as scripts/<script>.py [args...]  (WSL jobs: .py or .sh)")
        notes = unpushed_warnings()
        if pull:
            self.git_pull()
        args = list(args)
        if "--source" in args:  # pipeline jobs: make sure the input video is on the worker
            self.ensure_file(Path(arg_value(args, "--source")))
        for flag in ("--calib", "--pitch"):   # own calibrations live in data/ (not in git): copy them too
            value = arg_value(args, flag)
            if value and Path(value).parts[:1] == ("data",):
                self.ensure_file(Path(value))
        if Path(script).name in DEVICE_SCRIPTS and "--device" not in args:
            args += ["--device", self.cfg.device]
        wsl_repo = self.cfg.wsl_repo.rstrip("/")
        job = {
            "name": name,
            "created": datetime.now().isoformat(timespec="seconds"),
            "backend": "remote",
            "repo": self.repo,
            # WSL jobs use the distro's own repo clone and .venv (scripts/wsl_job.sh); WIN_REPO tells
            # them where the Windows clone is (/mnt/<drive>/...), to copy results there for fetching.
            "python": "wsl.exe" if wsl else f"{self.repo}\\.venv\\Scripts\\python.exe",
            "args": (["-d", wsl, "-u", "root", "--", "env", f"WIN_REPO={self.cfg.repo_in_wsl}",
                      "bash", "-l", f"{wsl_repo}/scripts/wsl_job.sh", script, *args]
                     if wsl else ["-u", script.replace("/", "\\"), *args]),
            "fetch": default_fetch(script, args) + (fetch or []),
        }
        job_b64 = base64.b64encode(json.dumps(job, indent=2).encode()).decode()
        d = self.job_dir(name)
        out = self.ps(f"""
$d = '{d}'
if (Test-Path "$d\\status.json") {{
    $s = Get-Content "$d\\status.json" -Raw | ConvertFrom-Json
    if ($s.state -eq 'running' -and $s.pid -and (Get-Process -Id $s.pid -ErrorAction SilentlyContinue)) {{ 'ALREADY_RUNNING'; exit 0 }}
    if (-not {'$true' if force else '$false'}) {{ 'EXISTS'; exit 0 }}
}}
if (Test-Path $d) {{ Remove-Item -Recurse -Force $d }}
New-Item -ItemType Directory -Force $d | Out-Null
[IO.File]::WriteAllText("$d\\job.json", [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{job_b64}')))
'{{"state": "starting"}}' | Set-Content "$d\\status.json"
$cmd = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{self.repo}\\scripts\\job_runner.ps1" -JobDir "' + $d + '"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cmd; CurrentDirectory = '{self.repo}' }}
"LAUNCHED return_value=$($r.ReturnValue)"
""")
        if "ALREADY_RUNNING" in out:
            raise JobError(f"Job '{name}' is already running on the worker.")
        if "EXISTS" in out:
            raise JobError(f"Job '{name}' already exists on the worker (finished or failed). Use another name, or force to replace it.")
        if "return_value=0" not in out:
            raise JobError(f"Launch failed:\n{out}")
        return notes + [f"Started '{name}' on the remote worker: {script} {' '.join(args)}"]

    def status(self, name: str, lines: int = 15) -> JobStatus:
        check_name(name)
        out = self.ps(f"""
$d = '{self.job_dir(name)}'
if (-not (Test-Path "$d\\status.json")) {{ '{{"state": "missing"}}'; exit 0 }}
$s = Get-Content "$d\\status.json" -Raw | ConvertFrom-Json
$alive = [bool]($s.pid -and (Get-Process -Id $s.pid -ErrorAction SilentlyContinue))
$log = @(); $err = @()
if ({lines} -gt 0 -and (Test-Path "$d\\stdout.log")) {{ $log = @(Get-Content "$d\\stdout.log" -Tail {lines} | ForEach-Object {{ "$_" }}) }}
if ((Test-Path "$d\\stderr.log") -and ((Get-Item "$d\\stderr.log").Length -gt 0)) {{ $err = @(Get-Content "$d\\stderr.log" -Tail 5 | ForEach-Object {{ "$_" }}) }}
[ordered]@{{ state = $s.state; started = $s.started; ended = $s.ended; exit_code = $s.exit_code; error = $s.error;
            alive = $alive; log = $log; err = $err }} | ConvertTo-Json -Compress -Depth 3
""")
        line = next((ln for ln in out.splitlines() if ln.startswith("{")), None)
        if line is None:
            raise JobError(f"Unexpected answer from the worker:\n{out}")
        s = json.loads(line)
        state = s.get("state") or "missing"
        if state == "running" and not s.get("alive"):
            state, s["error"] = "stopped", "process gone (e.g. the PC restarted)"
        as_list = lambda v: [] if v is None else ([v] if isinstance(v, str) else list(v))
        return JobStatus(name, self.name, state, s.get("started"), s.get("ended"), s.get("exit_code"),
                         s.get("error"), as_list(s.get("log")), as_list(s.get("err")))

    def fetch(self, name: str) -> list[Path]:
        """Copy the job's logs and results to the same paths on this machine."""
        check_name(name)
        listing = self.ps(f"""
$repo = '{self.repo}'
$d = '{self.job_dir(name)}'
if (-not (Test-Path "$d\\job.json")) {{ "NO_JOB"; exit 0 }}
$job = Get-Content "$d\\job.json" -Raw | ConvertFrom-Json
$patterns = @("outputs\\jobs\\{name}\\*") + @($job.fetch)
foreach ($p in $patterns) {{
  Get-ChildItem -Path (Join-Path $repo ($p -replace '/', '\\')) -File -ErrorAction SilentlyContinue |
    ForEach-Object {{ "FILE " + $_.FullName.Substring($repo.Length + 1) }}
}}
""")
        if "NO_JOB" in listing:
            raise JobError(f"No job named '{name}' on the worker")
        files = sorted({line[5:].strip() for line in listing.splitlines() if line.startswith("FILE ")})
        out = []
        for rel in files:
            dest = REPO_ROOT / Path(*rel.split("\\"))
            self.scp_from(rel, dest)
            out.append(dest)
        return out

    def list(self) -> list[JobStatus]:
        out = self.ps(f"""
$root = '{self.repo}\\outputs\\jobs'
if (-not (Test-Path $root)) {{ exit 0 }}
Get-ChildItem $root -Directory | Sort-Object LastWriteTime | ForEach-Object {{
  $s = if (Test-Path "$($_.FullName)\\status.json") {{ Get-Content "$($_.FullName)\\status.json" -Raw | ConvertFrom-Json }}
  "JOB " + ([ordered]@{{ name = $_.Name; state = $s.state; started = $s.started; ended = $s.ended; exit_code = $s.exit_code }} | ConvertTo-Json -Compress)
}}
""")
        jobs = []
        for line in out.splitlines():
            if line.startswith("JOB "):
                s = json.loads(line[4:])
                jobs.append(JobStatus(s["name"], self.name, s.get("state") or "missing", s.get("started"),
                                      s.get("ended"), s.get("exit_code")))
        return jobs


def get_backend(settings: Settings | None = None, name: str | None = None) -> LocalBackend | RemoteBackend:
    """The configured backend (settings.backend), or `name` ("local"/"remote") to override it."""
    settings = settings or load_settings()
    choice = name or settings.backend
    if choice == "local":
        return LocalBackend(settings)
    if choice == "remote":
        return RemoteBackend(settings)
    raise JobError(f"Unknown backend {choice!r} (local or remote)")
