"""Pitch-area filter: keep only people whose feet are on (or right next to) the pitch.

Why: the detector finds *every* person, but stats and the ground truth only care about players.
On SoccerTrack v2 with tiling, about half of our boxes were people off the pitch (benches,
coaches, spectators, kids in a practice area), which count as false positives.

How:
- The pitch outline is a polygon in image pixels that follows the outer white lines
  (touchlines + goal lines). For a **fixed camera** it's drawn once per camera setup and saved
  as JSON (see `configs/pitch/`), like a one-time calibration. For a moving camera (Veo
  follow-cam) the outline will come from per-frame pitch mapping in Phase 3 instead.
- A person's position is their **foot point**: the bottom-centre of the box.
- A box is kept if the foot point is inside the polygon, or outside by at most
  `margin_frac` × box height (min `MIN_MARGIN_PX`). The margin is relative to the box height so
  it scales with distance: a player taking a throw-in stands just outside the line, and a
  far-away player's whole box is only ~40 px tall.

Limits: people standing *on* the pitch who aren't players (referees) are kept; people right on
the touchline (assistant referees, a coach at the line) may be kept too.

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
