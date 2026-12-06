"""Runs ONE local background job (the local twin of scripts/job_runner.ps1).

    python -m soccer_analysis.job_runner outputs/jobs/NAME

Started by jobs.LocalBackend.start in its own session, so the job keeps running when the
terminal or web server that started it exits. Reads job.json (python, args, repo), writes
stdout.log, stderr.log and status.json (state, pid, start/end time, exit code). On macOS it
also runs `caffeinate` so the Mac doesn't sleep while the job runs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main(job_dir: Path) -> int:
    job = json.loads((job_dir / "job.json").read_text())
    status_path = job_dir / "status.json"
    started = datetime.now().isoformat(timespec="seconds")

    def write(**fields) -> None:
        status_path.write_text(json.dumps({"started": started, **fields}) + "\n")

    try:
        with open(job_dir / "stdout.log", "wb") as out, open(job_dir / "stderr.log", "wb") as err:
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"}
            p = subprocess.Popen([job["python"], *job["args"]], cwd=job["repo"], stdout=out, stderr=err,
                                 stdin=subprocess.DEVNULL, env=env)
            write(state="running", pid=p.pid)
            awake = None
            if sys.platform == "darwin" and shutil.which("caffeinate"):
                awake = subprocess.Popen(["caffeinate", "-i", "-w", str(p.pid)])  # no idle sleep while it runs
            code = p.wait()
            if awake:
                awake.wait()
        state = "finished" if code == 0 else "failed"
        write(state=state, pid=p.pid, ended=datetime.now().isoformat(timespec="seconds"), exit_code=code)
        return code
    except Exception as e:  # noqa: BLE001 - record any launch problem in status.json
        write(state="failed", ended=datetime.now().isoformat(timespec="seconds"), error=str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
