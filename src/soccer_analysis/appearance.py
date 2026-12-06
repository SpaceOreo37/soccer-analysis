"""Appearance stage: a small shirt-colour histogram for every confident person detection.

Why: the trackers only use motion and box overlap, so when two players cross they can swap
IDs. Players of different teams (and referees) wear different colours, so a colour description
of each box lets later steps (stitch.py) refuse joins between different-looking tracks and
split a track where its colour suddenly changes (a swap).

How (per detection at or above the person operating threshold):
1. Take the **shirt area**: rows 15-55% of the box height, the middle 50% of its width
   (avoids shorts/socks/legs, background at the sides, and most of the head).
2. Convert to HSV (hue = colour, saturation = how colourful, value = brightness).
3. Drop **grass** pixels (green hue, at least moderately saturated).
4. Histogram: colourful pixels into 12 hue x 2 saturation bins; greyish pixels (white, black,
   grey shirts) into 4 brightness bins. 28 numbers, normalised to sum 1.
   Shirts are then compared with the Bhattacharyya distance (0 = identical, 1 = no overlap).

Input:  <run_dir>/detect.json + detections.parquet, and the video.
Output: <run_dir>/appearance.parquet: one row per described detection: frame, x1..y2 (exactly
        the detection's box, used to join with tracks), pixels (shirt pixels used), c00..c27.

Needs the video frames, so it runs where the video is (the GPU worker for full matches). It's CPU
work: decoding + one colour conversion per frame. Our own code (Apache-2.0) + OpenCV.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from soccer_analysis.tables import read_detections, read_json, write_json

SHIRT_ROWS = (0.15, 0.55)
SHIRT_COLS = (0.25, 0.75)
N_HUE, N_SAT, N_GREY = 12, 2, 4
DIM = N_HUE * N_SAT + N_GREY
COLOURFUL_SAT = 60          # saturation (0-255) above which a pixel counts as coloured
GRASS_HUE = (30, 90)        # OpenCV hue is 0-180; green grass is roughly 35-85
MIN_PIXELS = 12             # fewer shirt pixels than this -> no histogram (row dropped)
COLUMNS = [f"c{i:02d}" for i in range(DIM)]


def shirt_histogram(hsv: np.ndarray, box: np.ndarray) -> tuple[np.ndarray | None, int]:
    """28-bin colour histogram of the shirt area of one box in an HSV frame."""
    height, width = hsv.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    r0, r1 = int(y1 + SHIRT_ROWS[0] * bh), int(np.ceil(y1 + SHIRT_ROWS[1] * bh))
    c0, c1 = int(x1 + SHIRT_COLS[0] * bw), int(np.ceil(x1 + SHIRT_COLS[1] * bw))
    r0, r1, c0, c1 = max(r0, 0), min(r1, height), max(c0, 0), min(c1, width)
    if r1 <= r0 or c1 <= c0:
        return None, 0
    crop = hsv[r0:r1, c0:c1].reshape(-1, 3).astype(np.int32)
    h, s, v = crop[:, 0], crop[:, 1], crop[:, 2]
    colourful = s >= COLOURFUL_SAT
    grass = colourful & (h >= GRASS_HUE[0]) & (h <= GRASS_HUE[1])
    keep = ~grass
    if keep.sum() < MIN_PIXELS:
        return None, int(keep.sum())
    col = keep & colourful
    grey = keep & ~colourful
    hue_bin = np.minimum(h[col] * N_HUE // 180, N_HUE - 1)
    sat_bin = (s[col] >= 160).astype(np.int32)
    bins = np.concatenate([hue_bin * N_SAT + sat_bin, N_HUE * N_SAT + np.minimum(v[grey] * N_GREY // 256, N_GREY - 1)])
    hist = np.bincount(bins, minlength=DIM).astype(np.float32)
    return hist / hist.sum(), int(keep.sum())


def bhattacharyya(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between histograms (rows), 0 = identical, 1 = no overlap. Broadcasts."""
    return np.sqrt(np.clip(1.0 - np.sum(np.sqrt(a * b), axis=-1), 0.0, 1.0))


def run_appearance(video: Path, run_dir: Path, min_confidence: float | None = None) -> Path:
    import cv2

    from soccer_analysis.video import iter_frames

    detect = read_json(run_dir / "detect.json")
    n_frames = detect["video"]["frames_processed"]
    threshold = detect["operating_threshold"]["person"] if min_confidence is None else min_confidence
    persons = (read_detections(run_dir)
               .filter((pl.col("label") == "person") & (pl.col("confidence") >= threshold))
               .sort("frame"))
    by_frame = {f: g.select("x1", "y1", "x2", "y2").to_numpy() for (f,), g in persons.group_by("frame")}

    rows_box, rows_frame, rows_hist, rows_pix = [], [], [], []
    t0 = time.perf_counter()
    for frame_idx, bgr in iter_frames(video, max_frames=n_frames):
        boxes = by_frame.get(frame_idx)
        if boxes is None or len(boxes) == 0:
            continue
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        for box in boxes:
            hist, pixels = shirt_histogram(hsv, box)
            if hist is None:
                continue
            rows_box.append(box)
            rows_frame.append(frame_idx)
            rows_hist.append(hist)
            rows_pix.append(pixels)
    seconds = time.perf_counter() - t0

    boxes = np.asarray(rows_box, dtype=np.float32).reshape(-1, 4)
    hists = np.asarray(rows_hist, dtype=np.float32).reshape(-1, DIM)
    table = pl.DataFrame({
        "frame": np.asarray(rows_frame, dtype=np.int32),
        "x1": boxes[:, 0], "y1": boxes[:, 1], "x2": boxes[:, 2], "y2": boxes[:, 3],
        "pixels": np.asarray(rows_pix, dtype=np.int32),
        **{c: hists[:, i] for i, c in enumerate(COLUMNS)},
    })
    table.write_parquet(run_dir / "appearance.parquet")
    write_json(run_dir / "appearance.json", {
        "stage": "appearance",
        "created": datetime.now().isoformat(timespec="seconds"),
        "video": str(video),
        "min_confidence": threshold,
        "detections_in": len(persons),
        "described": len(table),
        "descriptor": {"shirt_rows": SHIRT_ROWS, "shirt_cols": SHIRT_COLS, "hue_bins": N_HUE,
                       "sat_bins": N_SAT, "grey_bins": N_GREY, "colourful_sat": COLOURFUL_SAT,
                       "grass_hue": GRASS_HUE},
        "seconds": round(seconds, 1),
        "fps": round(n_frames / seconds, 1) if seconds else None,
    })
    return run_dir


def load_appearance(run_dir: Path) -> pl.DataFrame | None:
    path = Path(run_dir) / "appearance.parquet"
    return pl.read_parquet(path) if path.exists() else None
