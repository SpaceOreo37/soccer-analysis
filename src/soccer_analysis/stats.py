"""Label-free quality and speed metrics for one run directory.

There is no ground truth for the sample clip, so these are *proxies*:
- persons per frame: at the detector's own operating threshold. Higher isn't automatically
  better: a COCO "person" model also finds coaches, ball boys and fans.
- ball rate: share of frames with at least one ball box at the threshold. Rendering keeps
  only the most confident one per frame (ball.py); "2+ ball candidates" shows how often the
  raw detector output had extra (false) balls. Without labels this can't separate true from
  false balls; check the video.
- track fragmentation: unique track IDs vs. how many tracks are active at once. With a
  perfect tracker on a 20 s clip, unique IDs is only a bit above active tracks (people
  entering/leaving view); every ID break adds one more ID.
- probable ID breaks: a track ends and, within `max_gap` frames, a new track starts less than
  one body-height away from where it ended. That's almost always the same person getting a
  new ID. It can NOT see ID *swaps* between two players; eyeball those in the video.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from soccer_analysis.tables import read_detections, read_json, read_tracks


def probable_id_breaks(tracks: pl.DataFrame, max_gap: int = 50, max_dist_heights: float = 1.0) -> int:
    """Count new tracks that start near where another track recently ended (greedy, one-to-one)."""
    if tracks.is_empty():
        return 0
    t = tracks.with_columns(cx=(pl.col("x1") + pl.col("x2")) / 2, cy=(pl.col("y1") + pl.col("y2")) / 2,
                            h=pl.col("y2") - pl.col("y1")).sort("frame")
    first = t.group_by("track_id").first()
    last = t.group_by("track_id").last()
    start_of_clip = int(t["frame"].min())
    end_of_clip = int(t["frame"].max())

    ends = [(int(r["frame"]), r["cx"], r["cy"], r["h"]) for r in last.iter_rows(named=True)
            if r["frame"] < end_of_clip]
    used = [False] * len(ends)
    breaks = 0
    for r in first.sort("frame").iter_rows(named=True):
        f0 = int(r["frame"])
        if f0 <= start_of_clip + 2:  # tracks present from the start are not "re-births"
            continue
        best, best_d = -1, np.inf
        for i, (f1, cx, cy, h) in enumerate(ends):
            if used[i] or not (f0 - max_gap <= f1 < f0):
                continue
            d = np.hypot(r["cx"] - cx, r["cy"] - cy)
            if d <= max_dist_heights * max(h, r["h"]) and d < best_d:
                best, best_d = i, d
        if best >= 0:
            used[best] = True
            breaks += 1
    return breaks


def run_stats(run_dir: Path, extra_ball_threshold: float = 0.3) -> dict[str, Any]:
    detect = read_json(run_dir / "detect.json")
    n = detect["video"]["frames_processed"]
    thr = detect["operating_threshold"]
    det = read_detections(run_dir)
    tracks = read_tracks(run_dir) if (run_dir / "tracks.parquet").exists() else pl.DataFrame()

    def per_frame_counts(df: pl.DataFrame) -> np.ndarray:
        counts = np.zeros(n, dtype=int)
        if not df.is_empty():
            vc = df.group_by("frame").len()
            counts[vc["frame"].to_numpy()] = vc["len"].to_numpy()
        return counts

    persons = per_frame_counts(det.filter((pl.col("label") == "person") & (pl.col("confidence") >= thr["person"])))
    ball_default = per_frame_counts(det.filter((pl.col("label") == "ball") & (pl.col("confidence") >= thr["ball"])))
    ball_low = per_frame_counts(det.filter((pl.col("label") == "ball") & (pl.col("confidence") >= extra_ball_threshold)))

    stats: dict[str, Any] = {
        "run": run_dir.name,
        "detector": detect["detector"]["name"],
        "input_px": detect["detector"].get("resolution") or detect["detector"].get("imgsz"),
        "frames": n,
        "operating_threshold": thr["person"],
        "ball_threshold": thr["ball"],
        **{k: detect["timing"].get(k) for k in ("setup_seconds", "burst_fps", "sustained_fps", "overall_fps")},
        "persons_per_frame_mean": round(float(persons.mean()), 1),
        "persons_per_frame_min_max": [int(persons.min()), int(persons.max())],
        "ball_frames_pct": round(100.0 * float((ball_default > 0).mean()), 1),
        f"ball_frames_pct_at_{extra_ball_threshold}": round(100.0 * float((ball_low > 0).mean()), 1),
        # raw detector output, before the one-ball-per-frame rule (ball.py) is applied
        "frames_with_2plus_ball_candidates_pct": round(100.0 * float((ball_default > 1).mean()), 1),
    }
    if not tracks.is_empty():
        active = per_frame_counts(tracks)
        lengths = tracks.group_by("track_id").len()["len"].to_numpy()
        unique = int(len(lengths))
        stats.update({
            "unique_track_ids": unique,
            "active_tracks_mean": round(float(active.mean()), 1),
            "ids_per_active_track": round(unique / max(float(active.mean()), 1e-9), 2),
            "median_track_length_frames": int(np.median(lengths)),
            "tracks_shorter_than_1s": int((lengths < round(detect["video"]["fps"])).sum()),
            "tracks_covering_90pct": int((lengths >= 0.9 * n).sum()),
            "probable_id_breaks": probable_id_breaks(tracks),
        })
    return stats
