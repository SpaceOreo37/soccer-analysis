"""Pitch calibration: map image pixels to real pitch positions in metres (fixed cameras).

Why: in the image, distances mean different things in different places. A far-away player
is ~40 px tall and a step of 1 m is a few pixels, while a near player is ~200 px tall. Two
players can also overlap in the image while standing 10 m apart (one behind the other). On
the pitch, in metres, a distance is a distance everywhere: a player runs at most ~9 m/s, and
two players 10 m apart can't be confused. That's what the tracker and stitching use when a
calibration is given (track.py, stitch.py), and what the radar view draws (radar.py).

Pitch coordinates: x = 0..105 m along the touchlines (goal line to goal line), y = 0..68 m
across (y = 0 is the far touchline, y = 68 the near one), as in SoccerTrack v2.

How the mapping is built from matched points (image pixel <-> pitch metres):
1. **Lens** (optional): wide-angle cameras bend straight lines. A fisheye lens model (camera
   matrix K, distortion D) "straightens" the image points first (cv2.fisheye.undistortPoints).
2. **Homography**: a flat pitch seen by a (straightened) camera maps to a top-down view by a
   3x3 projective transform, fitted to all points by least squares (cv2.findHomography).
3. **Spline correction**: whatever the first two steps get wrong (the panorama is stitched
   from several lenses) is corrected by a thin-plate spline fitted to the leftover errors
   (scipy RBFInterpolator), so the mapping passes exactly through every calibration point and
   bends smoothly in between.
Checked by leaving out one interior point at a time (SoccerTrack v2, 3 clips): about
0.1-3 m error, up to ~5 m far from any point. Players' foot points are the box bottom-centre.

For a moving camera (Veo follow-cam) the points will come from detected pitch landmarks in
every frame (Phase 3); this module is the fixed-camera version.

JSON format (configs/calib/<dataset>/<seq>.json):
    {"image_size": [w, h], "pitch_size": [105, 68],
     "lens": {"model": "fisheye", "K": 3x3, "D": [4], "P": 3x3} or null,
     "points": [[image_x, image_y, pitch_x, pitch_y], ...], "source": "...", "created": "..."}

Our own code (Apache-2.0); uses OpenCV (Apache-2.0) and scipy (BSD).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0


class PitchMap:
    """Image pixels -> pitch metres for one fixed camera."""

    def __init__(self, points: np.ndarray, lens: dict | None = None, image_size: tuple[int, int] | None = None,
                 pitch_size: tuple[float, float] = (PITCH_LENGTH, PITCH_WIDTH), source: str = "") -> None:
        import cv2
        from scipy.interpolate import RBFInterpolator

        points = np.asarray(points, dtype=np.float64)
        self.image_size = tuple(image_size) if image_size else None
        self.pitch_size = tuple(pitch_size)
        self.lens = lens
        self.source = source
        self.n_points = len(points)
        image, pitch = points[:, :2], points[:, 2:]
        flat = self._undistort(image)
        self.H, _ = cv2.findHomography(flat, pitch, 0)
        base = cv2.perspectiveTransform(flat[None], self.H)[0]
        self.residual = RBFInterpolator(flat, pitch - base, kernel="thin_plate_spline", smoothing=0.0)
        err = np.linalg.norm(pitch - base, axis=1)
        self.homography_error_m = {"median": round(float(np.median(err)), 2), "max": round(float(err.max()), 2)}

    def _undistort(self, xy: np.ndarray) -> np.ndarray:
        if not self.lens:
            return xy
        import cv2
        if self.lens.get("model") != "fisheye":
            raise ValueError(f"unknown lens model {self.lens.get('model')!r}")
        K, D, P = (np.asarray(self.lens[k], dtype=np.float64) for k in ("K", "D", "P"))
        return cv2.fisheye.undistortPoints(xy[None], K, D.reshape(4, 1), P=P)[0]

    def to_pitch(self, xy: np.ndarray) -> np.ndarray:
        """(N, 2) image pixels -> (N, 2) pitch metres."""
        import cv2

        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if len(xy) == 0:
            return np.empty((0, 2))
        flat = self._undistort(xy)
        return cv2.perspectiveTransform(flat[None], self.H)[0] + self.residual(flat)

    def feet_to_pitch(self, xyxy: np.ndarray) -> np.ndarray:
        """Boxes (N, 4) -> foot points (box bottom-centre) in pitch metres (N, 2)."""
        xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
        return self.to_pitch(np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1))

    def info(self) -> dict:
        return {"source": self.source, "points": self.n_points, "lens": (self.lens or {}).get("model"),
                "homography_error_m": self.homography_error_m}


def load_pitch_map(path: Path) -> PitchMap:
    data = json.loads(Path(path).read_text())
    return PitchMap(np.asarray(data["points"]), lens=data.get("lens"), image_size=data.get("image_size"),
                    pitch_size=data.get("pitch_size", (PITCH_LENGTH, PITCH_WIDTH)), source=str(path))


def check_size(pmap: PitchMap, width: int, height: int, path: Path) -> None:
    if pmap.image_size and tuple(pmap.image_size) != (width, height):
        raise ValueError(f"calibration {path} is for {pmap.image_size[0]}x{pmap.image_size[1]}, "
                         f"video is {width}x{height}")
