"""ID-free team metrics: the team's shape and position over time, from pitch positions plus the
team of each box (shirt colour), without trusting tracker IDs.

Per sampled frame and team, from the outfield players seen (goalkeepers and odd shirts left out):
- field_position_m: how far the team's centre (mean position) is from its own goal line.
- width_m: touchline-to-touchline spread (widest minus narrowest player, across the pitch).
- depth_m: spread along the pitch (deepest to most advanced player).
- area_m2: compactness, the area inside the team's outline (convex hull); smaller = more compact.
- def_line_m: defensive line height, the mean distance of the back line from its own goal.
- gap_def_mid_m / gap_mid_att_m: distance between lines (back line to midfield, midfield to attack).

Lines: the outfield players, ordered by distance from their own goal, are split into the three
groups that are tightest along the pitch (the best of all possible splits; back line and
midfield at least 2 players, attack at least 1). This needs no formation and no IDs, but it is a
simplification: a full-back pushed up joins the midfield, and a missing player shifts the split.

Shape numbers need MIN_PLAYERS of a team's 10 outfield players on screen in that frame; with fewer
the frame is skipped for that team (width, depth and area shrink when players are missing).
Our own code (Apache-2.0).
"""

from __future__ import annotations

import numpy as np
import polars as pl

MIN_PLAYERS = 7      # outfield players of a team seen in a frame to measure its shape
SAMPLE_S = 0.2       # measure every 0.2 s ...
STEP_S = 1.0         # ... and keep one value per second (median), so one bad frame can't dominate
SMOOTH_S = 5.0       # charts: rolling mean over this many seconds

METRICS = {   # key: (short title, unit, one-line explanation for captions)
    "field_position_m": ("Team position", "m from own goal",
                         "how far the team's centre is from its own goal line (higher = further up the pitch)"),
    "def_line_m": ("Defensive line height", "m from own goal",
                   "mean distance of the back line from its own goal line"),
    "width_m": ("Width", "m", "spread across the pitch, widest to narrowest outfield player"),
    "depth_m": ("Depth", "m", "spread along the pitch, deepest to most advanced outfield player"),
    "area_m2": ("Compactness (area)", "m²", "area inside the team's outline; smaller = more compact"),
    "gap_def_mid_m": ("Back line to midfield", "m", "distance between the back line and the midfield line"),
    "gap_mid_att_m": ("Midfield to attack", "m", "distance between the midfield line and the attack line"),
}


def _hull_area(x: np.ndarray, y: np.ndarray) -> float:
    import cv2

    pts = np.stack([x, y], 1).astype(np.float32)
    return float(cv2.contourArea(cv2.convexHull(pts)))


def three_lines(u: np.ndarray, min_sizes: tuple[int, int, int] = (2, 2, 1)) -> tuple[float, float, float] | None:
    """Mean of each line (back, midfield, attack) along the pitch: the split of the sorted
    positions `u` into three consecutive groups with the smallest total spread (sum of squares)."""
    u = np.sort(u)
    n = len(u)
    if n < sum(min_sizes):
        return None
    c1 = np.concatenate([[0.0], np.cumsum(u)])
    c2 = np.concatenate([[0.0], np.cumsum(u * u)])

    def sse(a: int, b: int) -> float:   # spread of u[a:b]
        s = c1[b] - c1[a]
        return c2[b] - c2[a] - s * s / (b - a)

    best = None
    for i in range(min_sizes[0], n - min_sizes[1] - min_sizes[2] + 1):
        for j in range(i + min_sizes[1], n - min_sizes[2] + 1):
            cost = sse(0, i) + sse(i, j) + sse(j, n)
            if best is None or cost < best[0]:
                best = (cost, i, j)
    _, i, j = best
    return float(u[:i].mean()), float(u[i:j].mean()), float(u[j:].mean())


def frame_metrics(pos: pl.DataFrame, defends: dict[str, str], length: float, fps: float,
                  min_players: int = MIN_PLAYERS, sample_s: float = SAMPLE_S) -> pl.DataFrame:
    """One row per sampled frame and team. `pos`: frame, team (A/B), pitch_x, pitch_y of outfield
    players only. `defends`: team -> "left" / "right" (the goal it defends, as seen from the camera)."""
    every = max(1, round(sample_s * fps))
    pos = pos.filter((pl.col("frame") % every == 0) & pl.col("team").is_in(["A", "B"])
                     & pl.col("pitch_x").is_not_null())
    rows = []
    for (frame, team), g in pos.group_by("frame", "team"):
        x, y = g["pitch_x"].to_numpy(), g["pitch_y"].to_numpy()
        u = x if defends[team] == "left" else length - x     # distance from its own goal line
        r = {"frame": int(frame), "team": team, "players": len(x)}
        if len(x) >= min_players:
            lines = three_lines(u)
            r.update(field_position_m=float(u.mean()), width_m=float(y.max() - y.min()),
                     depth_m=float(u.max() - u.min()), area_m2=_hull_area(x, y),
                     def_line_m=lines[0], gap_def_mid_m=lines[1] - lines[0], gap_mid_att_m=lines[2] - lines[1])
        rows.append(r)
    schema = {"frame": pl.Int64, "team": pl.String, "players": pl.Int64} | {k: pl.Float64 for k in METRICS}
    return pl.DataFrame(rows, schema=schema).sort("frame", "team")


def per_second(fm: pl.DataFrame, fps: float, step_s: float = STEP_S) -> pl.DataFrame:
    """Median of each metric per second and team (frames without enough players are ignored)."""
    return (fm.with_columns((pl.col("frame") / fps // step_s * step_s).alias("t_s"))
              .group_by("t_s", "team")
              .agg(pl.col("players").median().alias("players_median"),
                   *[pl.col(k).median() for k in METRICS],
                   (pl.col("field_position_m").is_not_null().mean()).alias("measured_share"))
              .sort("t_s", "team"))


def smooth(ps: pl.DataFrame, seconds: float = SMOOTH_S, step_s: float = STEP_S) -> pl.DataFrame:
    """Rolling mean over `seconds` (centred), per team; needs at least half the window measured."""
    w = max(1, round(seconds / step_s))
    return ps.sort("t_s").with_columns(
        [pl.col(k).rolling_mean(w, center=True, min_samples=max(1, w // 2)).over("team").alias(k) for k in METRICS])


def summarise(ps: pl.DataFrame) -> dict:
    """Clip averages per team (mean of the per-second values) + share of seconds measured."""
    out = {}
    for team in ("A", "B"):
        g = ps.filter(pl.col("team") == team)
        out[team] = {k: (round(float(g[k].mean()), 1) if g[k].drop_nulls().len() else None) for k in METRICS}
        out[team]["seconds_measured_share"] = round(float(g["field_position_m"].is_not_null().mean()), 3) if len(g) else 0.0
        out[team]["players_seen_median"] = float(g["players_median"].median()) if len(g) else 0.0
    return out
