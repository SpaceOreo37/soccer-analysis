"""Render a radar (top-down pitch) video from a run's tracks in pitch metres.

Needs a tracks.parquet with pitch_x / pitch_y, i.e. tracking run with a pitch calibration
(run_pipeline.py --calib ..., evaluate_mot.py --calib-dir ...). With --gt (a MOT ground-truth
file) and --calib, the labelled positions are drawn in a second panel next to ours.

Example (SoccerTrack v2 test clip M7, first 30 s, our tracks vs the ground truth):
    uv run python scripts/render_radar.py \\
        --run-dir outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto-pitch-ocsort-stitch-colour-gated/128057 \\
        --gt outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto-pitch-ocsort-stitch-colour-gated/gt/128057.txt \\
        --calib configs/calib/soccertrack-v2/128057.json --frame-base 0 --seconds 30
With the ball (our ball track from the pretrained model's detections, and the dataset's
reference ball in the ground-truth panel):
    uv run python scripts/render_radar.py \
        --run-dir outputs/eval/soccertrack-v2/rfdetr-medium-st2-tiling-auto-pitchm-ocsort-stitch-colour-gated-thr0.7/128057 \
        --ball-det-dir outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto/128057 \
        --gt outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto/gt/128057.txt --ball-ref 128057 \
        --calib configs/calib/soccertrack-v2/128057.json --frame-base 0 --seconds 240 --out outputs/coach/128057/radar-ball.mp4
Output: <run-dir>/radar.mp4 (H.264) unless --out is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from soccer_analysis.calibration import load_pitch_map
from soccer_analysis.evaluate import read_mot
from soccer_analysis.radar import render_radar
from soccer_analysis.tables import read_json, read_tracks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="run folder with tracks.parquet (+ detect.json)")
    parser.add_argument("--gt", type=Path, help="MOT ground-truth file to draw next to ours (needs --calib)")
    parser.add_argument("--calib", type=Path, help="pitch calibration JSON (to map the ground truth)")
    parser.add_argument("--frame-base", type=int, default=1, help="first frame number in the ground truth")
    parser.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    parser.add_argument("--seconds", type=float, default=30.0, help="length in seconds")
    parser.add_argument("--out", type=Path, help="default: <run-dir>/radar.mp4")
    parser.add_argument("--ball-det-dir", type=Path,
                        help="run folder whose detections.parquet has the ball class (pretrained RF-DETR) "
                             "to draw our ball track (needs --calib); our fine-tuned model has no ball class")
    parser.add_argument("--ball-params", default="{}", help="JSON overrides of ball.BallParams")
    parser.add_argument("--ball-ref", help="SoccerTrack v2 sequence id: draw its reference ball in the --gt panel "
                                           "(data/soccertrack-v2/ball + configs/ball-reference/soccertrack-v2.json)")
    args = parser.parse_args()

    tracks = read_tracks(args.run_dir)
    if "pitch_x" not in tracks.columns:
        raise SystemExit(f"{args.run_dir}/tracks.parquet has no pitch_x/pitch_y: re-run tracking with a calibration")
    fps = read_json(args.run_dir / "detect.json")["video"]["fps"]
    start = int(round(args.start * fps))
    end = start + int(round(args.seconds * fps))
    panels = [("Ours (tracker IDs)", tracks.select("frame", "track_id", "pitch_x", "pitch_y"), "track_id")]
    if args.gt:
        if not args.calib:
            parser.error("--gt needs --calib")
        pmap = load_pitch_map(args.calib)
        gt = read_mot(args.gt).with_columns((pl.col("frame") - args.frame_base).alias("frame"))
        xy = pmap.feet_to_pitch(np.stack([gt["x"], gt["y"], gt["x"] + gt["w"], gt["y"] + gt["h"]], axis=1))
        gt = gt.select("frame", "id").with_columns(pl.Series("pitch_x", xy[:, 0]), pl.Series("pitch_y", xy[:, 1]))
        panels.append(("Ground truth (labelled IDs)", gt, "id"))
    balls = [None] * len(panels)
    if args.ball_det_dir:
        if not args.calib:
            parser.error("--ball-det-dir needs --calib")
        import json

        from soccer_analysis.ball import BallParams, track_ball
        from soccer_analysis.tables import read_detections

        balls[0] = track_ball(read_detections(args.ball_det_dir), load_pitch_map(args.calib), fps,
                              BallParams(**json.loads(args.ball_params)))
        print(f"ball track: {len(balls[0])} frames with a ball "
              f"({int((balls[0]['source'] == 'filled').sum())} filled in)")
    if args.ball_ref and args.gt:
        import json
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evaluate_ball import reference

        repo = Path(__file__).resolve().parents[1]
        offsets = json.loads((repo / "configs/ball-reference/soccertrack-v2.json").read_text())
        n = read_json(args.run_dir / "detect.json")["video"]["frames_processed"]
        ref = reference(repo / "data/soccertrack-v2/ball", offsets, args.ball_ref, n)
        ok = ~np.isnan(ref[:, 0])
        balls[1] = pl.DataFrame({"frame": np.arange(n)[ok], "pitch_x": ref[ok, 0], "pitch_y": ref[ok, 1]})
    out = args.out or args.run_dir / "radar.mp4"
    calib_info = read_json(args.run_dir / "track.json").get("calibration") or {}
    render_radar(panels, out, fps, start, end, header=args.run_dir.name, balls=balls,
                 pitch_size=tuple(calib_info.get("pitch_size") or (105.0, 68.0)))
    print(f"wrote {out} ({end - start} frames)")


if __name__ == "__main__":
    main()
