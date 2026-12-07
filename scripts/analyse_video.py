"""One video -> everything the web app's results page shows. Runs as a job on any backend
(local or the remote GPU worker), so it only uses files that exist on the machine running it.

    uv run python scripts/analyse_video.py --source data/uploads/x.mp4 --name my-job \
        --calib configs/calib/soccertrack-v2/128057.json --pitch configs/pitch/soccertrack-v2/128057.json

Steps (printed as "[step k/n] ..." so the web app can show progress):
  1. run_pipeline.py: detect (fine-tuned RF-DETR if its weights are on this machine, else the
     pretrained one), shirt colours, track -> outputs/runs/<clip>/web-<name>/
     With a calibration but no outline (own cameras), people off the pitch are dropped using the
     calibration (pitch filter in metres, {"calib_only": true}).
  2. with a pitch calibration: coach_report.py (team heatmaps, average shape, distance per
     track + reliability flags), team_metrics.py + team_report.py (team metrics without player
     IDs and the rule-based Team report notes) and render_radar.py (top-down radar video);
     without one: the annotated video only (positions on the pitch need a calibration).
  3. outputs/analyses/<name>/analysis.json: what was made, with which settings, and notes.
Results: outputs/analyses/<name>/ (small files; `fetch` copies them back from the worker).

--reuse-run DIR skips step 1 and uses an earlier tracked run (e.g. a labelled SoccerTrack clip
tracked for evaluation); --register also lists the analysis in the web app (as a finished local job).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from soccer_analysis.settings import REPO_ROOT

FINE_TUNED = Path("outputs/train/rfdetr-medium-st2/checkpoint_best_total.pth")  # current best (2026-12-03)
FINE_TUNED_THRESHOLD = 0.7                                                       # chosen on val


def step(k: int, n: int, text: str) -> None:
    print(f"[step {k}/{n}] {text}", flush=True)


def run(cmd: list[str]) -> None:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([sys.executable, "-u", *map(str, cmd)], cwd=REPO_ROOT)
    if r.returncode != 0:
        sys.exit(f"step failed (exit {r.returncode}): {cmd[0]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True, help="video inside the repo (e.g. data/uploads/x.mp4)")
    p.add_argument("--name", required=True, help="analysis name (= the job name)")
    p.add_argument("--calib", type=Path, help="pitch calibration JSON (fixed camera): needed for radar/heatmaps/distances")
    p.add_argument("--pitch", type=Path, help="pitch outline JSON (fixed camera): drop people off the pitch")
    p.add_argument("--detector", choices=["auto", "fine-tuned", "pretrained"], default="auto",
                   help="auto: the fine-tuned model if its weights are on this machine")
    p.add_argument("--max-frames", type=int, help="only the first N frames (quick tests)")
    p.add_argument("--radar-seconds", type=float, default=0, help="radar video length (0 = the whole clip)")
    p.add_argument("--device", default="auto")
    p.add_argument("--reuse-run", type=Path, help="skip detection/tracking: use this tracked run folder")
    p.add_argument("--register", action="store_true", help="also list it in the web app (finished local job)")
    a = p.parse_args()

    t0 = time.perf_counter()
    out = REPO_ROOT / "outputs" / "analyses" / a.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    run_name = f"web-{a.name}"
    run_dir = REPO_ROOT / "outputs" / "runs" / a.source.stem / run_name
    if a.reuse_run:
        run_dir = (REPO_ROOT / a.reuse_run).resolve()
        if not (run_dir / "tracks.parquet").exists():
            sys.exit(f"no tracks.parquet in {a.reuse_run}")
    notes: list[str] = []
    n = 3 if a.calib else 2

    weights = None
    if a.reuse_run:
        detect = json.loads((run_dir / "detect.json").read_text())["detector"]
        weights = detect.get("fine_tuned")
        notes.append(f"Made from an earlier tracked run ({a.reuse_run.as_posix()}), not re-detected.")
    elif a.detector in ("auto", "fine-tuned"):
        if (REPO_ROOT / FINE_TUNED).exists():
            weights = FINE_TUNED
        elif a.detector == "fine-tuned":
            sys.exit(f"fine-tuned weights not found on this machine: {FINE_TUNED}")
        else:
            notes.append("Fine-tuned weights not found on this machine: used the pretrained detector "
                         "(more false boxes, fewer far-side players).")

    step(1, n, "detect players, shirt colours, track" + (" (reused)" if a.reuse_run else ""))
    cmd = ["scripts/run_pipeline.py", "--source", a.source, "--run-name", run_name,
           "--stages", "detect,appearance,track", "--device", a.device]
    if weights:
        cmd += ["--weights", weights, "--person-threshold", FINE_TUNED_THRESHOLD]
    if a.calib:
        cmd += ["--calib", a.calib]
    if a.pitch:
        cmd += ["--pitch", a.pitch]
    elif a.calib:   # own cameras have no outline file: drop people off the pitch using the calibration alone
        cmd += ["--pitch-filter-args", json.dumps({"calib_only": True})]
    if a.max_frames:
        cmd += ["--max-frames", a.max_frames]
    if not a.reuse_run:
        run(cmd)

    made = {}
    if a.calib:
        step(2, n, "coach outputs: team heatmaps, average shape, distances")
        run(["scripts/coach_report.py", "--run-dir", run_dir, "--out", out, "--name", a.source.stem])
        made.update(heatmaps="heatmaps.png", shape="shape.png", distance="distance.png", tracks="tracks.csv",
                    summary="summary.json", readme="README.md")
        run(["scripts/team_metrics.py", "--run-dir", run_dir, "--out", out, "--name", a.source.stem])
        run(["scripts/team_report.py", "--dir", out])
        made.update(team_metrics="team_metrics.json", team_charts="overview.png", team_report="team_report.json")
        step(3, n, "radar video")
        fps = json.loads((run_dir / "detect.json").read_text())["video"]["fps"]
        frames = json.loads((run_dir / "detect.json").read_text())["video"]["frames_processed"]
        seconds = a.radar_seconds or frames / fps
        run(["scripts/render_radar.py", "--run-dir", run_dir, "--out", out / "radar.mp4", "--seconds", seconds])
        made["radar"] = "radar.mp4"
    else:
        step(2, n, "annotated video (no pitch calibration: no radar, heatmaps or distances)")
        run(["scripts/run_pipeline.py", "--source", a.source, "--run-name", run_name, "--stages", "render"])
        shutil.copy(run_dir / "annotated.mp4", out / "annotated.mp4")
        made["annotated"] = "annotated.mp4"
        notes.append("No pitch calibration for this video, so positions on the pitch (radar, heatmaps, shape, "
                     "distances) can't be computed. Make one for this camera with the calibration tool "
                     "(link on the home page), then analyse the video again with it.")

    (out / "analysis.json").write_text(json.dumps({
        "name": a.name, "video": a.source.as_posix(), "finished": datetime.now().isoformat(timespec="seconds"),
        "seconds_taken": round(time.perf_counter() - t0, 1),
        "detector": "fine-tuned (SoccerTrack, 30 epochs), person threshold 0.7" if weights else "pretrained RF-DETR Medium",
        "calibration": a.calib.as_posix() if a.calib else None, "pitch_outline": a.pitch.as_posix() if a.pitch else None,
        "max_frames": a.max_frames, "files": made, "notes": notes}, indent=2) + "\n")
    if a.register:   # list it in the web app like a finished local analysis
        rec = REPO_ROOT / "outputs" / "web" / "analyses" / f"{a.name}.json"
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(json.dumps({
            "name": a.name, "video": a.source.as_posix(), "backend": "local",
            "calib": a.calib.as_posix() if a.calib else None, "pitch": a.pitch.as_posix() if a.pitch else None,
            "max_frames": a.max_frames, "created": datetime.now().isoformat(timespec="seconds"),
            "phase": "done", "error": None, "notes": []}, indent=2) + "\n")
        (out / "job-log.txt").write_text("(made with analyse_video.py --register; no job log)\n")
    print(f"done in {time.perf_counter() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
