"""Ball: at most one ball per frame, and a ball track over time.

There is only one ball on the pitch, but detectors report many "balls": heads, shoes, pitch
marks, and **things that never move** (a spare ball or cone beside the pitch). On SoccerTrack's
panoramas the pretrained RF-DETR reports ~15-23 ball candidates per frame (>= 0.1), and its most
confident one is a stationary object off the touchline in most frames.

Two rules:
- `best_ball_per_frame` (simple, used by the video renderer): the single most confident ball box
  at or above the threshold.
- `track_ball` (needs a pitch calibration; works in metres):
  1. candidates >= `min_conf`, no more than `pitch_margin_m` outside the lines;
  2. **static filter:** drop candidates in a spot (a `static_cell_px` pixel cell) that has a ball
     candidate in more than `static_frac` of the frames of its `static_window_s` block;
  3. keep the most likely (most confident) remaining candidate per frame;
  4. **link over time:** a detection joins a recent piece of track (ended <= `max_gap` frames
     ago) if reaching it needs at most `max_speed` m/s; otherwise it starts a new piece. Pieces
     with fewer than `min_len` detections are dropped (isolated false balls, impossible jumps);
  5. **fill** gaps of up to `max_gap` frames inside a piece in straight lines, and **smooth**
     positions over `smooth` frames.
  Output: one row per frame with a ball: frame, pixel centre (cx, cy), pitch_x / pitch_y,
  confidence, source ("detected" / "filled").

The saved detections.parquet keeps every candidate (>= 0.1), so these rules run on saved files
without re-detecting. Our own code (Apache-2.0), numpy + polars.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl


def best_ball_per_frame(detections: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Return at most one ball row per frame: the most confident one with confidence >= threshold."""
    return (
        detections.filter((pl.col("label") == "ball") & (pl.col("confidence") >= threshold))
        .sort(["frame", "confidence"], descending=[False, True])
        .unique(subset="frame", keep="first", maintain_order=True)
    )


@dataclass
class BallParams:
    """Defaults chosen on the SoccerTrack v2 validation clips (M2 + M10), 2026-12-04."""
    min_conf: float = 0.45
    pitch_margin_m: float = 3.0
    static_cell_px: int = 20
    static_window_s: float = 60.0
    static_frac: float = 0.1     # a spot with a "ball" in > 10% of a 60 s block's frames is static
    max_speed: float = 40.0      # m/s (hard shots are ~30 m/s; airborne balls look faster on the ground plane)
    max_gap: int = 75            # frames (3 s at 25 fps)
    min_len: int = 10            # detections per piece of track
    smooth: int = 5              # frames

    def to_dict(self) -> dict:
        return asdict(self)


def ball_candidates(detections: pl.DataFrame, pitch_map, fps: float, p: BallParams) -> pl.DataFrame:
    """Ball boxes >= min_conf with pixel centre, pitch position and a `static` flag."""
    from soccer_analysis.calibration import PITCH_LENGTH, PITCH_WIDTH

    d = detections.filter((pl.col("label") == "ball") & (pl.col("confidence") >= p.min_conf))
    if d.is_empty():
        return d.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in ("cx", "cy", "pitch_x", "pitch_y")]
                              + [pl.lit(False).alias("static")])
    xy = pitch_map.feet_to_pitch(d.select("x1", "y1", "x2", "y2").to_numpy())  # ball on the ground: bottom centre
    d = d.with_columns(((pl.col("x1") + pl.col("x2")) / 2).alias("cx"), ((pl.col("y1") + pl.col("y2")) / 2).alias("cy"),
                       pl.Series("pitch_x", xy[:, 0]), pl.Series("pitch_y", xy[:, 1]))
    m = p.pitch_margin_m
    d = d.filter(pl.col("pitch_x").is_between(-m, PITCH_LENGTH + m) & pl.col("pitch_y").is_between(-m, PITCH_WIDTH + m))
    # static filter: how many frames of the surrounding window have a candidate in the same pixel cell
    win = max(int(round(p.static_window_s * fps)), 1)
    d = d.with_columns((pl.col("cx") // p.static_cell_px).cast(pl.Int32).alias("_gx"),
                       (pl.col("cy") // p.static_cell_px).cast(pl.Int32).alias("_gy"),
                       (pl.col("frame") // win).alias("_w"))
    occ = (d.select("_gx", "_gy", "_w", "frame").unique()
             .group_by("_gx", "_gy", "_w").agg(pl.len().alias("_n")))
    d = d.join(occ, on=["_gx", "_gy", "_w"], how="left")
    return d.with_columns((pl.col("_n") > p.static_frac * win).alias("static")).drop("_gx", "_gy", "_w", "_n")


def track_ball(detections: pl.DataFrame, pitch_map, fps: float, p: BallParams | None = None) -> pl.DataFrame:
    """The ball track (see module docstring). Empty frames have no row."""
    p = p or BallParams()
    cand = ball_candidates(detections, pitch_map, fps, p).filter(~pl.col("static"))
    top = (cand.sort(["frame", "confidence"], descending=[False, True])
               .unique(subset="frame", keep="first", maintain_order=True).sort("frame"))
    cols = ["frame", "cx", "cy", "pitch_x", "pitch_y", "confidence"]
    if top.is_empty():
        return pl.DataFrame(schema={**{c: pl.Float64 for c in cols}, "frame": pl.Int64, "source": pl.String})
    f = top["frame"].to_numpy()
    xy = top.select("pitch_x", "pitch_y").to_numpy()

    # link into pieces: join the most recent piece that ends within max_gap and is reachable
    piece = np.full(len(f), -1)
    last: dict[int, int] = {}  # piece -> index of its last detection
    n_pieces = 0
    for i in range(len(f)):
        best = None
        for k, j in last.items():
            dt = f[i] - f[j]
            if dt <= p.max_gap + 1 and np.linalg.norm(xy[i] - xy[j]) / (dt / fps) <= p.max_speed:
                if best is None or f[j] > f[last[best]]:
                    best = k
        if best is None:
            best, n_pieces = n_pieces, n_pieces + 1
        piece[i] = best
        last[best] = i
        last = {k: j for k, j in last.items() if f[i] - f[j] <= p.max_gap + 1}
    sizes = np.bincount(piece)
    keep = sizes[piece] >= p.min_len
    det = top.filter(pl.Series(keep)).with_columns(pl.Series("piece", piece[keep]))

    # fill gaps inside pieces, then smooth
    out = []
    for (_k,), g in det.group_by("piece"):
        g = g.sort("frame")
        frames = np.arange(int(g["frame"][0]), int(g["frame"][-1]) + 1)
        filled = pl.DataFrame({"frame": frames}).join(g.select(cols), on="frame", how="left")
        filled = filled.with_columns(
            pl.when(pl.col("confidence").is_null()).then(pl.lit("filled")).otherwise(pl.lit("detected")).alias("source"),
            *[pl.col(c).interpolate() for c in ("cx", "cy", "pitch_x", "pitch_y")])
        if p.smooth > 1:
            filled = filled.with_columns([pl.col(c).rolling_mean(p.smooth, center=True, min_samples=1)
                                          for c in ("cx", "cy", "pitch_x", "pitch_y")])
        out.append(filled)
    if not out:
        return pl.DataFrame(schema={**{c: pl.Float64 for c in cols}, "frame": pl.Int64, "source": pl.String})
    # pieces can overlap in time (rare): keep the detected/most confident row per frame
    res = pl.concat(out).sort(["frame", "confidence"], descending=[False, True], nulls_last=True)
    return res.unique(subset="frame", keep="first", maintain_order=True).sort("frame")
