"""Compare pipeline runs on the same clip: a metrics table, and optionally a side-by-side video.

Reads only saved stage files (no models are run). Writes comparison.md + comparison.json next to
the run directories.

    uv run python scripts/compare_runs.py outputs/runs/2e57b9_0_20s/{yolo-baseline,rfdetr-nano,rfdetr-medium} \
        --side-by-side yolo-baseline rfdetr-medium
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from soccer_analysis.render import side_by_side
from soccer_analysis.stats import run_stats

ROWS = [
    ("input_px", "Input size (px)"),
    ("operating_threshold", "Person confidence threshold"),
    ("ball_threshold", "Ball confidence threshold"),
    ("burst_fps", "Detection speed, burst (fps, first 50 frames)"),
    ("sustained_fps", "Detection speed, sustained (fps, 2nd half)"),
    ("persons_per_frame_mean", "Persons per frame (mean)"),
    ("persons_per_frame_min_max", "Persons per frame (min-max)"),
    ("ball_frames_pct", "Frames with ball, at threshold (%)"),
    ("ball_frames_pct_at_0.3", "Frames with ball, conf >= 0.3 (%)"),
    ("frames_with_2plus_ball_candidates_pct", "Frames with 2+ ball candidates, before top-1 rule (%)"),
    ("unique_track_ids", "Unique track IDs"),
    ("active_tracks_mean", "Active tracks per frame (mean)"),
    ("ids_per_active_track", "IDs per active track (lower = steadier)"),
    ("median_track_length_frames", "Median track length (frames)"),
    ("tracks_shorter_than_1s", "Tracks shorter than 1 s"),
    ("tracks_covering_90pct", "Tracks lasting >= 90% of clip"),
    ("probable_id_breaks", "Probable ID breaks (estimated)"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories (same clip)")
    parser.add_argument("--side-by-side", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="run names to put left/right, e.g. yolo-baseline rfdetr-medium")
    args = parser.parse_args()

    stats = [run_stats(r) for r in args.runs]
    out_dir = args.runs[0].parent
    header = "| Metric | " + " | ".join(s["run"] for s in stats) + " |"
    lines = [header, "|" + "---|" * (len(stats) + 1)]
    for key, title in ROWS:
        cells = []
        for s in stats:
            v = s.get(key, "")
            cells.append("-".join(map(str, v)) if isinstance(v, list) else str(v))
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (out_dir / "comparison.md").write_text(table + "\n")
    (out_dir / "comparison.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(table)

    if args.side_by_side:
        left, right = (out_dir / name for name in args.side_by_side)
        out = out_dir / f"side_by_side_{left.name}_vs_{right.name}.mp4"
        titles = []
        for run in (left, right):
            d = json.loads((run / "detect.json").read_text())["detector"]
            px = d.get("resolution") or d.get("imgsz")
            titles.append(f"{d['name']} ({px} px) + ByteTrack")
        side_by_side(left / "annotated.mp4", right / "annotated.mp4", out, *titles)
        print(f"\nSide-by-side: {out}")


if __name__ == "__main__":
    main()
