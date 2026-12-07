"""The local, private web app's API (FastAPI). Start it with `uv run python scripts/web.py`.

Private by design: it listens on 127.0.0.1 only (not the network), accepts only requests
addressed to localhost (blocks DNS-rebinding tricks from other web pages), has no accounts and
no cloud. Videos are uploaded from the browser into data/uploads/ (gitignored) on this machine.

Analyses run as background jobs on a backend from configs/local.toml (jobs.py): "local" (this
machine) or "remote" (the SSH GPU worker; the video is copied there and the small results are
fetched back when the job finishes). Each analysis = one job running scripts/analyse_video.py.

    GET  /api/settings                    backends, calibrations, uploaded videos
    PUT  /api/videos/{filename}           upload (raw request body, streamed to disk)
    POST /api/analyses                    start: {video, backend, calib, max_frames}
    GET  /api/analyses                    list
    GET  /api/analyses/{name}             state, progress, log tail, results
    GET  /api/analyses/{name}/files/{f}   result files (images, videos, csv)
"""

from __future__ import annotations

import csv
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from soccer_analysis.jobs import JobError, JobStatus, get_backend
from soccer_analysis.settings import REPO_ROOT, ConfigError, load_settings

STATIC = Path(__file__).parent / "static"
UPLOADS = REPO_ROOT / "data" / "uploads"
RECORDS = REPO_ROOT / "outputs" / "web" / "analyses"
ANALYSES = REPO_ROOT / "outputs" / "analyses"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts"}
SCRIPT = "scripts/analyse_video.py"
STEP_RE = re.compile(r"\[step (\d+)/(\d+)\] (.*)")
DETECT_RE = re.compile(r"detect (\d+)/(\d+) frames")

app = FastAPI(title="soccer-analysis (local)", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_lock = threading.Lock()
_busy: dict[str, str] = {}                              # analysis name -> "submitting" | "fetching"
_status_cache: dict[str, tuple[float, JobStatus]] = {}   # remote status, refreshed at most every few s


# ------------------------------------------------------------------------------------ helpers
def _safe_name(text: str, limit: int = 60) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-.")[:limit] or "video"


def _record_path(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", name):
        raise HTTPException(404, "no such analysis")
    return RECORDS / f"{name}.json"


def _read_record(name: str) -> dict:
    p = _record_path(name)
    if not p.exists():
        raise HTTPException(404, "no such analysis")
    return json.loads(p.read_text())


def _write_record(rec: dict) -> None:
    RECORDS.mkdir(parents=True, exist_ok=True)
    _record_path(rec["name"]).write_text(json.dumps(rec, indent=2) + "\n")


def _update_record(name: str, **fields) -> dict:
    with _lock:
        rec = _read_record(name)
        rec.update(fields)
        _write_record(rec)
        return rec


def _repo_rel(path: str, under: str, suffixes: set[str]) -> Path:
    """A repo-relative path that must stay inside `under` (no ../ tricks) and exist."""
    p = (REPO_ROOT / path).resolve()
    if not p.is_relative_to((REPO_ROOT / under).resolve()) or p.suffix.lower() not in suffixes or not p.is_file():
        raise HTTPException(400, f"not a valid file under {under}/: {path}")
    return p.relative_to(REPO_ROOT)


def _calibrations() -> list[str]:
    return sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "configs" / "calib").rglob("*.json"))


def _videos() -> list[dict]:
    out = []
    for folder in (UPLOADS, REPO_ROOT / "data" / "clips"):
        if folder.exists():
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in VIDEO_EXT and p.is_file():
                    out.append({"path": p.relative_to(REPO_ROOT).as_posix(), "size_mb": round(p.stat().st_size / 1e6, 1)})
    return out


def _progress(st: JobStatus) -> dict:
    """Best guess from the log: which step, and how far detection got."""
    step, n, label, frac = 0, 0, "", 0.0
    for line in st.log_tail:
        if m := STEP_RE.search(line):
            step, n, label, frac = int(m[1]), int(m[2]), m[3], 0.0
        elif (m := DETECT_RE.search(line)) and step == 1:
            frac = 0.8 * int(m[1]) / max(int(m[2]), 1)   # detection is most of step 1
    if st.state == "finished":
        return {"step": n, "steps": n, "label": "done", "fraction": 1.0}
    return {"step": step, "steps": n, "label": label,
            "fraction": round(((step - 1) + frac) / n, 3) if n and step else 0.0}


def _status(rec: dict) -> JobStatus:
    name = rec["name"]
    if rec["backend"] == "remote":
        cached = _status_cache.get(name)
        if cached and time.time() - cached[0] < 4:
            return cached[1]
    st = get_backend(load_settings(), rec["backend"]).status(name, lines=40)
    if rec["backend"] == "remote":
        _status_cache[name] = (time.time(), st)
    return st


def _results(name: str) -> dict | None:
    d = ANALYSES / name
    if not (d / "analysis.json").exists():
        return None
    res = {"analysis": json.loads((d / "analysis.json").read_text())}
    if (d / "summary.json").exists():
        res["summary"] = json.loads((d / "summary.json").read_text())
    if (d / "tracks.csv").exists():
        with (d / "tracks.csv").open() as f:
            res["tracks"] = list(csv.DictReader(f))
    return res


def _in_thread(name: str, phase: str, work) -> None:
    """Run slow work (SSH, copying a video, fetching) without blocking the web page."""
    with _lock:
        if name in _busy:
            return
        _busy[name] = phase

    def body() -> None:
        try:
            work()
        except (JobError, ConfigError, OSError) as e:
            _update_record(name, error=str(e), phase="error")
        finally:
            with _lock:
                _busy.pop(name, None)

    threading.Thread(target=body, daemon=True).start()


# -------------------------------------------------------------------------------------- pages
@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/analysis/{name}")
def analysis_page(name: str) -> FileResponse:
    return FileResponse(STATIC / "analysis.html")


# ---------------------------------------------------------------------------------------- API
@app.get("/api/settings")
def settings() -> dict:
    s = load_settings()
    remote_ok = bool(s.remote.host and s.remote.repo)
    return {"default_backend": s.backend if (s.backend == "local" or remote_ok) else "local",
            "backends": {"local": {"available": True, "device": s.device},
                         "remote": {"available": remote_ok,
                                    "note": "" if remote_ok else "set [remote] in configs/local.toml"}},
            "calibrations": _calibrations(), "videos": _videos()}


@app.put("/api/videos/{filename}")
async def upload_video(filename: str, request: Request) -> dict:
    name = _safe_name(Path(filename).stem, 50) + Path(filename).suffix.lower()
    if Path(name).suffix not in VIDEO_EXT:
        raise HTTPException(400, f"not a video file type: {filename}")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    size = int(request.headers.get("content-length") or 0)
    dest, k = UPLOADS / name, 2
    while dest.exists() and dest.stat().st_size != size:   # same name, different file: don't overwrite
        dest, k = UPLOADS / f"{Path(name).stem}-{k}{Path(name).suffix}", k + 1
    if dest.exists():
        async for _ in request.stream():                   # identical file already here: reuse it
            pass
    else:
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        tmp.rename(dest)
    return {"path": dest.relative_to(REPO_ROOT).as_posix(), "size_mb": round(dest.stat().st_size / 1e6, 1)}


class NewAnalysis(BaseModel):
    video: str
    backend: str = "local"
    calib: str | None = None
    max_frames: int | None = None


@app.post("/api/analyses")
def start_analysis(req: NewAnalysis) -> dict:
    video = _repo_rel(req.video, "data", VIDEO_EXT)
    calib = _repo_rel(req.calib, "configs/calib", {".json"}) if req.calib else None
    pitch = None
    if calib:   # the matching pitch outline, if there is one (configs/pitch/<dataset>/<clip>.json)
        cand = REPO_ROOT / "configs" / "pitch" / calib.relative_to("configs/calib")
        pitch = cand.relative_to(REPO_ROOT) if cand.exists() else None
    if req.backend not in ("local", "remote"):
        raise HTTPException(400, "backend must be local or remote")
    try:
        backend = get_backend(load_settings(), req.backend)
    except (JobError, ConfigError) as e:
        raise HTTPException(400, str(e))
    name = _safe_name(f"{video.stem[:36]}-{datetime.now():%Y%m%d-%H%M%S}")
    args = ["--source", video.as_posix(), "--name", name]
    if calib:
        args += ["--calib", calib.as_posix()]
    if pitch:
        args += ["--pitch", pitch.as_posix()]
    if req.max_frames:
        args += ["--max-frames", str(int(req.max_frames))]
    rec = {"name": name, "video": video.as_posix(), "backend": req.backend,
           "calib": calib.as_posix() if calib else None, "pitch": pitch.as_posix() if pitch else None,
           "max_frames": req.max_frames, "created": datetime.now().isoformat(timespec="seconds"),
           "phase": "submitting", "error": None, "notes": []}
    with _lock:
        _write_record(rec)

    def submit() -> None:
        notes = backend.start(name, SCRIPT, args)
        _update_record(name, phase="submitted", notes=[n for n in notes if n.startswith("WARNING")])

    _in_thread(name, "submitting", submit)
    return {"name": name}


@app.get("/api/analyses")
def list_analyses() -> list[dict]:
    if not RECORDS.exists():
        return []
    recs = [json.loads(p.read_text()) for p in RECORDS.glob("*.json")]
    for r in recs:
        r["has_results"] = (ANALYSES / r["name"] / "analysis.json").exists()
    return sorted(recs, key=lambda r: r["created"], reverse=True)


@app.get("/api/analyses/{name}")
def get_analysis(name: str) -> dict:
    rec = _read_record(name)
    busy = _busy.get(name)
    # while results are being copied back, some files may be missing: don't show them yet
    out = {**rec, "busy": busy, "status": None, "progress": None,
           "results": None if busy == "fetching" else _results(name)}
    if rec["phase"] == "done" and out["results"] is not None:   # finished and here: no need to ask the worker
        out["progress"] = {"step": 0, "steps": 0, "label": "done", "fraction": 1.0}
        log = ANALYSES / name / "job-log.txt"
        out["status"] = JobStatus(name, rec["backend"], "finished",
                                  log_tail=log.read_text().splitlines()[-40:] if log.exists() else []).to_dict()
    elif rec["phase"] in ("submitted", "fetching", "done"):
        try:
            st = _status(rec)
        except (JobError, ConfigError) as e:
            out["status_error"] = str(e)   # e.g. the worker is unreachable right now
        else:
            out["status"] = st.to_dict()
            out["progress"] = _progress(st)
            if busy == "fetching":
                pass
            elif st.state == "finished" and out["results"] is None and rec["backend"] == "remote":
                def fetch(st=st) -> None:
                    get_backend(load_settings(), "remote").fetch(name)
                    (ANALYSES / name / "job-log.txt").write_text("\n".join(st.log_tail) + "\n")
                    _update_record(name, phase="done")
                _in_thread(name, "fetching", fetch)
                out["busy"] = "fetching"
            elif st.state == "finished" and rec["phase"] != "done" and out["results"] is not None:
                (ANALYSES / name / "job-log.txt").write_text("\n".join(st.log_tail) + "\n")
                _update_record(name, phase="done")
    return out


@app.get("/api/analyses/{name}/files/{filename}")
def analysis_file(name: str, filename: str) -> FileResponse:
    _read_record(name)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(png|mp4|csv|json|md)", filename):
        raise HTTPException(404, "no such file")
    p = ANALYSES / name / filename
    if not p.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(p)
