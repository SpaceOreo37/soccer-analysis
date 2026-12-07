"""Run our detection + tracking pipeline (src/soccer_analysis) on a video, stage by stage.

Stages (each reads the previous stage's files, so any stage can be re-run on its own):
    detect  RF-DETR -> detect.json, frames.parquet, detections.parquet
    appearance  shirt-colour histograms per person box -> appearance.parquet (needs the video; runs
            automatically (colour matching is on by default) when detections are new or the file is missing)
    track   OC-SORT + stitching (default) on saved detections -> track.json, tracks.parquet
    render  annotated.mp4 drawn from the saved files

Output: outputs/runs/<clip>/<run-name>/ (run-name defaults to rfdetr-<size>).

Examples:
    uv run python scripts/run_pipeline.py --source data/clips/2e57b9_0_20s.mp4 --size medium
    # re-track + re-render only (e.g. after changing tracker settings), no detection:
    uv run python scripts/run_pipeline.py --source data/clips/2e57b9_0_20s.mp4 --size medium --stages track,render
    # track + render the YOLO baseline's exported detections with the same tracker:
    uv run python scripts/run_pipeline.py --source data/clips/2e57b9_0_20s.mp4 --run-name yolo-baseline --stages track,render
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from soccer_analysis.detect import DEFAULT_SIZE, RFDETR_SIZES, run_detection
from soccer_analysis.appearance import run_appearance
from soccer_analysis.render import render_run
from soccer_analysis.settings import resolve_device
from soccer_analysis.stats import run_stats
from soccer_analysis.track import DEFAULT_SPACE, DEFAULT_TRACKER, SPACES, TRACKERS, run_tracking

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES = ("detect", "appearance", "track", "render")
DEFAULT_STAGES = ("detect", "track", "render")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="input video")
    parser.add_argument("--size", choices=sorted(RFDETR_SIZES), default=DEFAULT_SIZE, help=f"RF-DETR size (default {DEFAULT_SIZE})")
    parser.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), mps (Mac GPU), cuda (NVIDIA / AMD ROCm), or cpu")
    parser.add_argument("--run-name", help="default: rfdetr-<size>")
    parser.add_argument("--weights", type=Path, help="fine-tuned RF-DETR checkpoint (persons only, no ball)")
    parser.add_argument("--person-threshold", type=float,
                        help="person confidence for tracking (default: the detector's operating threshold; "
                             "the fine-tuned model was tuned at 0.7)")
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES), help=f"comma-separated subset of {STAGES}")
    parser.add_argument("--max-frames", type=int, help="only the first N frames (smoke tests)")
    parser.add_argument("--tracker", default=DEFAULT_TRACKER, choices=sorted(TRACKERS),
                        help=f"default {DEFAULT_TRACKER} (+ its tuned settings); bytetrack was the earlier default")
    parser.add_argument("--tracker-args", type=json.loads, default=None,
                        help='extra tracker settings as JSON, e.g. \'{"lost_track_buffer": 150, "iou": "giou"}\'')
    parser.add_argument("--colour", action=argparse.BooleanOptionalAction, default=True,
                        help="use shirt colours (appearance stage) when stitching: split swaps, colour-checked joins; "
                             "on by default, --no-colour to turn off")
    parser.add_argument("--stitch", action=argparse.BooleanOptionalAction, default=True,
                        help="re-join broken tracks afterwards (stitch.py); on by default, --no-stitch to turn off")
    parser.add_argument("--pitch", type=Path,
                        help="pitch outline JSON for a fixed camera (configs/pitch/...): drop people off the pitch")
    parser.add_argument("--calib", type=Path,
                        help="pitch calibration JSON for a fixed camera (configs/calib/...): positions in metres "
                             "(pitch_x, pitch_y in tracks.parquet), used by the tracker (--space)")
    parser.add_argument("--space", choices=SPACES,
                        help=f"gated: image boxes + a penalty for matches far apart on the pitch; pitch: track "
                             f"boxes in metres; image: ignore the calibration when tracking "
                             f"(default: {DEFAULT_SPACE} with --calib, else image)")
    parser.add_argument("--pitch-filter-args", type=json.loads, default=None,
                        help='pitch filter with a calibration (metres, per track), e.g. '
                             '\'{"margin_m": 5, "track_margin_m": 1, "track_min_frac": 0.5}\'; '
                             '\'{"mode": "outline"}\' = the old per-box image filter')
    parser.add_argument("--tiling", choices=["auto", "on", "off"], default="auto",
                        help="auto: tile very wide frames (>= 2:1, e.g. panoramas), not 16:9 video")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown:
        parser.error(f"unknown stage(s): {sorted(unknown)}")
    source = args.source.resolve()
    run_dir = REPO_ROOT / "outputs" / "runs" / source.stem / (args.run_name or f"rfdetr-{args.size}")

    if "detect" in stages:
        t = time.perf_counter()
        run_detection(source, run_dir, size=args.size, device=args.device, max_frames=args.max_frames,
                      tiling=args.tiling, weights=args.weights)
        timing = json.loads((run_dir / "detect.json").read_text())["timing"]
        print(f"detect: {time.perf_counter() - t:.1f} s | burst {timing.get('burst_fps')} fps | "
              f"sustained {timing.get('sustained_fps')} fps")
    if "appearance" in stages or (args.colour and args.stitch and "track" in stages and
                                  ("detect" in stages or not (run_dir / "appearance.parquet").exists())):
        t = time.perf_counter()
        run_appearance(source, run_dir)
        print(f"appearance: {time.perf_counter() - t:.1f} s")
    if "track" in stages:
        t = time.perf_counter()
        run_tracking(run_dir, pitch=args.pitch, tracker=args.tracker, tracker_args=args.tracker_args,
                     stitch=args.stitch, colour=args.colour, calib=args.calib, space=args.space,
                     pitch_filter_args=args.pitch_filter_args, person_threshold=args.person_threshold)
        print(f"track:  {time.perf_counter() - t:.1f} s")
    if "render" in stages:
        t = time.perf_counter()
        out = render_run(source, run_dir)
        print(f"render: {time.perf_counter() - t:.1f} s -> {out}")
    print(json.dumps(run_stats(run_dir), indent=2))


if __name__ == "__main__":
    main()
