"""Radar view: a top-down pitch drawing with every tracked player as a dot, as a video.

Input: positions in pitch metres per frame (tracks.parquet with pitch_x / pitch_y, written by
track.py when a pitch calibration is given; see calibration.py). Optionally a second panel,
e.g. the ground truth mapped the same way, drawn next to it for comparison.

Each dot is labelled with its track ID and coloured by it (same ID = same colour), with a short
fading trail of where it was in the last second, so ID swaps are easy to spot: two dots trade
colours and labels. Positions are smoothed over a few frames for display only (foot points on
the far side jitter in depth: one pixel there is ~0.5 m).

Pitch markings: FIFA standard dimensions on a 105 x 68 m pitch (x along the touchlines, y = 0 at
the far touchline, as seen from the camera).

Our own code (Apache-2.0); drawing with OpenCV (Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from soccer_analysis.calibration import PITCH_LENGTH, PITCH_WIDTH
from soccer_analysis.video import H264Writer

GRASS = (60, 120, 50)        # BGR
LINE = (235, 235, 235)
OUTSIDE = (45, 95, 40)
PX_PER_M = 8                 # drawing scale
MARGIN_M = 5
TRAIL_FRAMES = 25            # 1 s at 25 fps
SMOOTH_FRAMES = 5            # display smoothing (centred rolling mean)


def _palette(track_id: int) -> tuple[int, int, int]:
    """A stable, bright colour per ID (golden-ratio hue steps)."""
    hue = int((track_id * 0.618033988749895 % 1.0) * 180)
    hsv = np.uint8([[[hue, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


class Pitch:
    """Pitch drawing; `to_px` maps metres to drawing pixels."""

    def __init__(self, px_per_m: float = PX_PER_M, margin_m: float = MARGIN_M,
                 length: float = PITCH_LENGTH, width: float = PITCH_WIDTH) -> None:
        self.s, self.m, self.L, self.W = px_per_m, margin_m, length, width
        w = int(round((length + 2 * margin_m) * px_per_m))
        h = int(round((width + 2 * margin_m) * px_per_m))
        self.size = (w + w % 2, h + h % 2)
        self.image = self._draw()

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        return np.round((np.asarray(xy, dtype=np.float64) + self.m) * self.s).astype(np.int32)

    def _draw(self) -> np.ndarray:
        L, W = self.L, self.W
        img = np.full((self.size[1], self.size[0], 3), OUTSIDE, dtype=np.uint8)
        p = lambda x, y: tuple(int(v) for v in self.to_px([x, y]))  # noqa: E731
        r = lambda m: int(round(m * self.s))  # noqa: E731
        cv2.rectangle(img, p(0, 0), p(L, W), GRASS, -1)
        for i in range(0, 10, 2):  # mowing stripes
            cv2.rectangle(img, p(i * L / 10, 0), p((i + 1) * L / 10, W), (66, 130, 56), -1)
        t = 2
        cv2.rectangle(img, p(0, 0), p(L, W), LINE, t)
        cv2.line(img, p(L / 2, 0), p(L / 2, W), LINE, t)
        cv2.circle(img, p(L / 2, W / 2), r(9.15), LINE, t, cv2.LINE_AA)
        cv2.circle(img, p(L / 2, W / 2), 3, LINE, -1)
        for side in (0, 1):
            x0 = 0 if side == 0 else L
            d = 1 if side == 0 else -1
            cv2.rectangle(img, p(x0, W / 2 - 20.16), p(x0 + d * 16.5, W / 2 + 20.16), LINE, t)  # penalty area
            cv2.rectangle(img, p(x0, W / 2 - 9.16), p(x0 + d * 5.5, W / 2 + 9.16), LINE, t)     # goal area
            cv2.rectangle(img, p(x0, W / 2 - 3.66), p(x0 - d * 2.0, W / 2 + 3.66), LINE, t)     # goal
            spot = (x0 + d * 11.0, W / 2)
            cv2.circle(img, p(*spot), 3, LINE, -1)
            # penalty arc: the part of the 9.15 m circle around the spot outside the penalty area
            half = np.degrees(np.arccos(5.5 / 9.15))
            start = (-half if side == 0 else 180 - half)
            cv2.ellipse(img, p(*spot), (r(9.15), r(9.15)), 0, start, start + 2 * half, LINE, t, cv2.LINE_AA)
        return img


def smooth_positions(df: pl.DataFrame, id_col: str = "track_id", window: int = SMOOTH_FRAMES) -> pl.DataFrame:
    """Centred rolling mean of pitch_x / pitch_y per ID (display only)."""
    if window <= 1:
        return df
    return df.sort(id_col, "frame").with_columns(
        pl.col("pitch_x").rolling_mean(window, center=True, min_samples=1).over(id_col),
        pl.col("pitch_y").rolling_mean(window, center=True, min_samples=1).over(id_col),
    )


def draw_ball(img: np.ndarray, pitch: Pitch, frame: int, ball: pl.DataFrame, trail: int = TRAIL_FRAMES) -> bool:
    """Ball: white dot (hollow where the position was filled in, not detected) + a yellow trail."""
    recent = ball.filter((pl.col("frame") > frame - trail) & (pl.col("frame") <= frame)).sort("frame")
    if recent.is_empty():
        return False
    pts = pitch.to_px(recent.select("pitch_x", "pitch_y").to_numpy())
    for k in range(1, len(pts)):
        if recent["frame"][k] - recent["frame"][k - 1] == 1:
            cv2.line(img, tuple(pts[k - 1]), tuple(pts[k]), (0, 220, 255), 2, cv2.LINE_AA)
    if recent["frame"][-1] != frame:
        return False
    x, y = (int(v) for v in pts[-1])
    filled = "source" in recent.columns and recent["source"][-1] == "filled"
    cv2.circle(img, (x, y), 5, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 4, (255, 255, 255), 1 if filled else -1, cv2.LINE_AA)
    return True


def draw_panel(pitch: Pitch, frame: int, df: pl.DataFrame, title: str, id_col: str = "track_id",
               trail: int = TRAIL_FRAMES, ball: pl.DataFrame | None = None) -> np.ndarray:
    """One radar frame: `df` has frame, <id_col>, pitch_x, pitch_y (only nearby frames needed);
    `ball` (optional) has frame, pitch_x, pitch_y[, source]."""
    img = pitch.image.copy()
    recent = df.filter((pl.col("frame") > frame - trail) & (pl.col("frame") <= frame))
    for (tid,), g in recent.sort("frame").group_by(id_col, maintain_order=True):
        colour = _palette(int(tid))
        pts = pitch.to_px(g.select("pitch_x", "pitch_y").to_numpy())
        for k in range(1, len(pts)):  # fading trail
            a = k / len(pts)
            c = tuple(int(v * a + g0 * (1 - a)) for v, g0 in zip(colour, GRASS))
            cv2.line(img, tuple(pts[k - 1]), tuple(pts[k]), c, 2, cv2.LINE_AA)
        if g["frame"][-1] == frame:
            x, y = (int(v) for v in pts[-1])
            cv2.circle(img, (x, y), 7, colour, -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 7, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(img, str(tid), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(img, str(tid), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    n = int((recent["frame"] == frame).sum())
    ball_txt = ""
    if ball is not None:
        ball_txt = "  |  ball: " + ("yes" if draw_ball(img, pitch, frame, ball, trail) else "not found")
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (25, 25, 25), -1)
    cv2.putText(img, f"{title}  |  {n} on screen{ball_txt}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)
    return img


def render_radar(panels: Sequence[tuple[str, pl.DataFrame, str]], out: Path, fps: float, start: int, end: int,
                 px_per_m: float = PX_PER_M, header: str = "",
                 balls: Sequence[pl.DataFrame | None] | None = None,
                 pitch_size: tuple[float, float] = (PITCH_LENGTH, PITCH_WIDTH)) -> Path:
    """Write a radar video for frames [start, end). `panels`: (title, positions, id column), drawn
    side by side; positions need frame, <id column>, pitch_x, pitch_y in metres. `balls`: one ball
    table (frame, pitch_x, pitch_y[, source]) or None per panel."""
    pitch = Pitch(px_per_m, length=pitch_size[0], width=pitch_size[1])
    balls = list(balls) if balls is not None else [None] * len(panels)
    data = [(t, smooth_positions(df.filter((pl.col("frame") >= start - TRAIL_FRAMES) & (pl.col("frame") < end)),
                                 id_col), id_col) for t, df, id_col in panels]
    w, h = pitch.size
    bar = 30
    with H264Writer(out, w * len(panels), h + bar, fps) as writer:
        for frame in range(start, end):
            imgs = [draw_panel(pitch, frame, df, t, id_col, ball=b) for (t, df, id_col), b in zip(data, balls)]
            canvas = np.hstack(imgs)
            top = np.full((bar, canvas.shape[1], 3), 15, dtype=np.uint8)
            secs = frame / fps
            cv2.putText(top, f"{header}   t = {int(secs // 60)}:{secs % 60:05.2f}  (frame {frame})", (8, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(np.vstack([top, canvas]))
    return out
