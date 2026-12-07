"""Pitch-area filter: keep only people whose feet are on (or right next to) the pitch.

Why: the detector finds *every* person, but stats and the ground truth only care about players.
On SoccerTrack v2 with tiling, about half of our boxes were people off the pitch (benches,
coaches, spectators, kids in a practice area), which count as false positives.

How:
- The pitch outline is a polygon in image pixels that follows the outer white lines
  (touchlines + goal lines). For a **fixed camera** it's drawn once per camera setup and saved
  as JSON (see `configs/pitch/`), like a one-time calibration. For a moving camera (e.g. handheld
  video) the outline will come from per-frame pitch mapping in Phase 3 instead.
- A person's position is their **foot point**: the bottom-centre of the box.
- A box is kept if the foot point is inside the polygon, or outside by at most
  `margin_frac` × box height (min `MIN_MARGIN_PX`). The margin is relative to the box height so
  it scales with distance: a player taking a throw-in stands just outside the line, and a
  far-away player's whole box is only ~40 px tall.

Limits: people standing *on* the pitch who aren't players (referees) are kept; people right on
the touchline (assistant referees, a coach at the line) may be kept too.

**With a pitch calibration** (calibration.py; default then, decided 2026-12-02) the filter works
in metres and decides per track instead of per box, because the per-box version dropped players
stepping off the pitch (throw-ins, corners, chasing the ball): their track broke and they came
back with a new ID. Two steps:
1. Before tracking, drop boxes whose foot point is more than `MARGIN_M` (5 m) outside the lines.
   Labelled players go up to ~5 m out; benches and staff are often 3-6 m out, so step 2 is needed.
2. After stitching, drop whole tracks that are mostly off the pitch: keep a track if at least
   `TRACK_MIN_FRAC` (half) of its boxes are at least 1 m *inside* the lines
   (`TRACK_MARGIN_M` = -1). Assistant referees walk along the touchline and are removed; a
   player who steps out for a throw-in keeps their track and ID.
SoccerTrack v2: tuning HOTA 42.41 -> 43.15, false boxes -42%; test 39.9 -> 40.3.

JSON format:
    {"image_size": [width, height], "polygon": [[x, y], ...], "source": "...", "created": "..."}

Our own code (Apache-2.0); uses OpenCV's pointPolygonTest (Apache-2.0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MARGIN_FRAC = 0.2     # allowed distance outside the outline, as a fraction of the box height
MIN_MARGIN_PX = 4.0

# With a pitch calibration (calibration.py), the filter works in metres and per track instead:
MARGIN_M = 5.0        # 1) per box, before tracking: drop foot points more than this far outside the lines
TRACK_MARGIN_M = -1.0  # 2) per track: a box counts as "on the pitch" up to this far outside the lines
                      #    (negative: at least this far inside) ...
TRACK_MIN_FRAC = 0.5  # ... and a track is kept if at least this share of its boxes is on the pitch
TRACK_STAGE = "after"  # apply 2) to the tracker's tracks "before" or "after" stitching


def outside_lines_m(xy: np.ndarray, length: float = 105.0, width: float = 68.0) -> np.ndarray:
    """Signed distance (metres) of pitch positions (N, 2) to the outer lines: positive outside,
    negative inside (minus the distance to the nearest line)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    dx = np.maximum(-xy[:, 0], xy[:, 0] - length)   # > 0 beyond a goal line
    dy = np.maximum(-xy[:, 1], xy[:, 1] - width)    # > 0 beyond a touchline
    outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
    return np.where((dx > 0) | (dy > 0), outside, np.maximum(dx, dy))


def drop_off_pitch_tracks(tracks, margin_m: float = TRACK_MARGIN_M, min_frac: float = TRACK_MIN_FRAC,
                          length: float = 105.0, width: float = 68.0):
    """Keep tracks (polars, with pitch_x/pitch_y) whose share of boxes within `margin_m` of the
    pitch is at least `min_frac`. Returns (tracks, tracks removed, boxes removed)."""
    import polars as pl

    if len(tracks) == 0:
        return tracks, 0, 0
    on = outside_lines_m(tracks.select("pitch_x", "pitch_y").to_numpy(), length, width) <= margin_m
    share = tracks.select("track_id").with_columns(pl.Series("_on", on)).group_by("track_id").agg(
        pl.col("_on").mean().alias("share"))
    bad = share.filter(pl.col("share") < min_frac)["track_id"]
    kept = tracks.filter(~pl.col("track_id").is_in(bad.implode()))
    return kept, len(bad), len(tracks) - len(kept)


def load_pitch(path: Path) -> dict:
    pitch = json.loads(Path(path).read_text())
    poly = np.asarray(pitch["polygon"], dtype=np.float32)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError(f"{path}: 'polygon' must be a list of at least 3 [x, y] points")
    pitch["polygon"] = poly
    return pitch


def check_size(pitch: dict, width: int, height: int, path: Path | str = "pitch") -> None:
    w, h = pitch.get("image_size", (width, height))
    if (int(w), int(h)) != (int(width), int(height)):
        raise ValueError(f"{path} was drawn for {w}x{h} frames, but the video is {width}x{height}")


def on_pitch(xyxy: np.ndarray, polygon: np.ndarray, margin_frac: float = MARGIN_FRAC,
             min_margin_px: float = MIN_MARGIN_PX) -> np.ndarray:
    """Boolean mask of boxes whose foot point is inside the polygon (+ margin)."""
    import cv2

    if len(xyxy) == 0:
        return np.zeros(0, dtype=bool)
    contour = polygon.reshape(-1, 1, 2).astype(np.float32)
    feet_x = (xyxy[:, 0] + xyxy[:, 2]) / 2
    feet_y = xyxy[:, 3]
    margin = np.maximum(min_margin_px, margin_frac * (xyxy[:, 3] - xyxy[:, 1]))
    # Signed distance to the outline: positive inside, negative outside.
    dist = np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), True)
                     for x, y in zip(feet_x, feet_y)])
    return dist >= -margin
