"""Score our tracks against labelled ground truth with standard multi-object-tracking metrics.

Ground truth and our output are both written as MOT-challenge text files, one box per line:
    frame, id, x_left, y_top, width, height, confidence, class, visibility, unused
MOT frames are normally 1-based; our stage files are 0-based, so we add the ground truth's
first frame number (`frame_base`) when writing.

Metrics come from Roboflow's `trackers.eval` (Apache-2.0), a port of TrackEval, the reference
implementation used in tracking papers. In one plain sentence each:
- HOTA: one overall score (0-100) that balances finding the players and keeping the same ID on
  the same player, averaged over strict and loose box-overlap requirements.
- DetA: the detection half of HOTA, i.e. how well our boxes match the labelled players.
- AssA: the association half of HOTA, i.e. how consistently each labelled player keeps one
  of our IDs over time.
- MOTA: 100 x (1 - (missed boxes + false boxes + ID switches) / labelled boxes); it can go
  negative when we produce many false boxes.
- IDF1: the share of boxes matched to the *right identity* over the whole clip (an F1 score of
  identity-consistent matches).
- IDSW: how many times a labelled player's matched track ID changed.
- FP / FN: our boxes with no labelled player (false positives) / labelled players we missed
  (false negatives), at 50% box overlap.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from soccer_analysis.tables import read_json, read_tracks

GT_COLUMNS = ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis", "unused"]
SUMMARY_COLUMNS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "CLR_FP", "CLR_FN", "MT", "ML"]


def read_mot(path: Path) -> pl.DataFrame:
    """Read a MOT text file (comma-separated, no header). Missing trailing columns are filled with -1."""
    df = pl.read_csv(path, has_header=False, infer_schema_length=10000)
    df = df.rename({old: new for old, new in zip(df.columns, GT_COLUMNS)})
    for col in GT_COLUMNS:
        if col not in df.columns:
            df = df.with_columns(pl.lit(-1).alias(col))
    return df.select(GT_COLUMNS)


def write_mot(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.select(GT_COLUMNS).write_csv(path, include_header=False, float_precision=2)


def tracks_to_mot(run_dir: Path, out_path: Path, frame_base: int = 1) -> int:
    """Write <run_dir>/tracks.parquet as a MOT tracker file. Returns the row count.

    frame_base: the ground truth's first frame number (MOT standard: 1). Our frames are 0-based.
    """
    t = read_tracks(run_dir)
    mot = t.select(
        (pl.col("frame") + frame_base).alias("frame"),
        pl.col("track_id").alias("id"),
        pl.col("x1").alias("x"),
        pl.col("y1").alias("y"),
        (pl.col("x2") - pl.col("x1")).alias("w"),
        (pl.col("y2") - pl.col("y1")).alias("h"),
        pl.col("confidence").alias("conf"),
        pl.lit(-1).alias("cls"),
        pl.lit(-1).alias("vis"),
        pl.lit(-1).alias("unused"),
    )
    write_mot(mot, out_path)
    return len(mot)


def frames_processed(run_dir: Path) -> int:
    return read_json(run_dir / "detect.json")["video"]["frames_processed"]


def evaluate(gt_dir: Path, tracker_dir: Path, scored_classes: list[int], distractor_classes: list[int]):
    """Score every <seq>.txt in tracker_dir against gt_dir/<seq>.txt. Returns a trackers BenchmarkResult."""
    from trackers.eval import evaluate_mot_sequences
    from trackers.eval.mot_classes import MOTClassConfig

    return evaluate_mot_sequences(
        gt_dir=gt_dir,
        tracker_dir=tracker_dir,
        metrics=["CLEAR", "HOTA", "Identity"],
        class_config=MOTClassConfig(scored_classes=scored_classes, distractor_classes=distractor_classes),
    )


def match_to_gt(tracks: pl.DataFrame, gt: pl.DataFrame, frame_base: int = 0, iou_min: float = 0.5) -> pl.DataFrame:
    """Add `gt_id` to every track box: the labelled player it overlaps best in that frame (one-to-one
    per frame, Hungarian matching on IoU >= iou_min), or -1. For checking analyses, not for scoring."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    gt = gt.with_columns((pl.col("frame") - frame_base).alias("frame"),
                         (pl.col("x") + pl.col("w")).alias("gx2"), (pl.col("y") + pl.col("h")).alias("gy2"))
    by_frame = {f: g for (f,), g in gt.group_by("frame")}
    tracks = tracks.with_row_index("_row")
    gt_id = np.full(len(tracks), -1, dtype=np.int64)
    for (f,), g in tracks.group_by("frame"):
        lab = by_frame.get(f)
        if lab is None:
            continue
        a = g.select("x1", "y1", "x2", "y2").to_numpy().astype(np.float64)
        b = lab.select("x", "y", "gx2", "gy2").to_numpy().astype(np.float64)
        ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
        inter = ix * iy
        area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
        iou = inter / (area(a)[:, None] + area(b)[None, :] - inter)
        r, c = linear_sum_assignment(-iou)
        ok = iou[r, c] >= iou_min
        gt_id[g["_row"].to_numpy()[r[ok]]] = lab["id"].to_numpy()[c[ok]]
    return tracks.drop("_row").with_columns(pl.Series("gt_id", gt_id))
