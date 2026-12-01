"""Ball selection: at most one ball per frame.

There is only one ball on the pitch, but detectors sometimes report extra "balls" (a head, a
shoe, a white pitch mark). At the 0.3 ball threshold, RF-DETR Medium had a second ball in 9.2%
of frames on the sample clip.

Current rule (simple): in each frame, keep only the single most confident ball box at or above
the threshold.

A smarter rule later would use where the ball was in previous frames: e.g. predict its next
position from its recent motion and pick the candidate closest to that, or use a dedicated ball
tracker. That would also help when the true ball scores lower than a false one.

The saved detections.parquet keeps every candidate (>= 0.1), so any rule can be applied later
without re-running detection.
"""

from __future__ import annotations

import polars as pl


def best_ball_per_frame(detections: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Return at most one ball row per frame: the most confident one with confidence >= threshold."""
    return (
        detections.filter((pl.col("label") == "ball") & (pl.col("confidence") >= threshold))
        .sort(["frame", "confidence"], descending=[False, True])
        .unique(subset="frame", keep="first", maintain_order=True)
    )
