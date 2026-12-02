"""Offline track stitching: join a track that ends to a track that starts soon after, nearby.

Online trackers (ByteTrack, OC-SORT) decide frame by frame, so when a player is missed for a
moment or two players cross, the player's track often ends and a *new* ID starts. We analyse
recorded video, so we can look at whole tracks afterwards and re-join the pieces:

1. For every track, take its last position and speed (end) and its first position (start).
   Positions are foot points (box bottom-centre).
2. Track A's end may link to track B's start if B starts after A ends, within `max_gap`
   frames, and B's first foot point is close to where A was heading, measured in **box
   heights** so it works for near and far players alike:
       distance <= base_dist + speed_slack * gap_seconds   (both in box heights)
   and the two boxes have similar heights.
3. All candidate links are solved together (Hungarian algorithm, cost = distance), so each
   end joins at most one start and vice versa. Chains A -> B -> C get one ID.
4. Optional: short gaps inside a track (including the joins) are filled by linear interpolation.

Our own code (Apache-2.0); uses scipy's linear_sum_assignment (BSD).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

MAX_GAP = 50          # frames (2 s at 25 fps)
BASE_DIST = 0.5       # box heights allowed with no gap
SPEED_SLACK = 1.5     # extra box heights allowed per second of gap
HEIGHT_RATIO = 1.5    # max ratio between the two box heights
VELOCITY_FRAMES = 10  # frames used to estimate a track's end speed
INTERPOLATE_GAP = 25  # fill gaps up to this many frames inside a joined track (0 = off)


def _foot(df: pl.DataFrame) -> np.ndarray:
    return np.stack([((df["x1"] + df["x2"]) / 2).to_numpy(), df["y2"].to_numpy()], axis=1)


def stitch_tracks(tracks: pl.DataFrame, fps: float, max_gap: int = MAX_GAP, base_dist: float = BASE_DIST,
                  speed_slack: float = SPEED_SLACK, height_ratio: float = HEIGHT_RATIO,
                  interpolate_gap: int = INTERPOLATE_GAP) -> tuple[pl.DataFrame, dict]:
    """Return (tracks with joined IDs, summary). Input columns: frame, track_id, x1, y1, x2, y2, ..."""
    if len(tracks) == 0:
        return tracks, {"links": 0}
    tracks = tracks.sort("track_id", "frame")
    ids, ends, starts = [], [], []
    for (tid,), g in tracks.group_by("track_id", maintain_order=True):
        feet = _foot(g)
        frames = g["frame"].to_numpy()
        h = (g["y2"] - g["y1"]).to_numpy()
        tail = slice(max(0, len(g) - VELOCITY_FRAMES), len(g))
        span = frames[tail][-1] - frames[tail][0]
        vel = (feet[tail][-1] - feet[tail][0]) / span if span > 0 else np.zeros(2)
        ids.append(tid)
        ends.append((frames[-1], feet[-1], vel, np.median(h[tail])))
        starts.append((frames[0], feet[0], np.median(h[:VELOCITY_FRAMES])))

    n = len(ids)
    cost = np.full((n, n), np.inf)
    for i, (f_end, p_end, vel, h_end) in enumerate(ends):
        for j, (f_start, p_start, h_start) in enumerate(starts):
            gap = f_start - f_end
            if i == j or gap <= 0 or gap > max_gap:
                continue
            if max(h_end, h_start) / max(min(h_end, h_start), 1e-6) > height_ratio:
                continue
            predicted = p_end + vel * gap
            dist = np.linalg.norm(p_start - predicted) / ((h_end + h_start) / 2)
            if dist <= base_dist + speed_slack * gap / fps:
                cost[i, j] = dist

    links = {}
    rows_ok = np.isfinite(cost).any(axis=1)
    cols_ok = np.isfinite(cost).any(axis=0)
    if rows_ok.any() and cols_ok.any():
        sub = cost[np.ix_(rows_ok, cols_ok)]
        r, c = linear_sum_assignment(np.where(np.isfinite(sub), sub, 1e6))
        ri, ci = np.flatnonzero(rows_ok), np.flatnonzero(cols_ok)
        for a, b in zip(r, c):
            if np.isfinite(sub[a, b]):
                links[ids[ri[a]]] = ids[ci[b]]

    # Follow chains: every track gets the ID of the first track in its chain.
    has_prev = set(links.values())
    new_id = {}
    for tid in ids:
        if tid in has_prev:
            continue
        cur = tid
        while True:
            new_id[cur] = tid
            if cur not in links:
                break
            cur = links[cur]
    out = tracks.with_columns(pl.col("track_id").replace_strict(new_id))

    filled = 0
    if interpolate_gap > 0 and links:
        out, filled = _interpolate(out, interpolate_gap)
    summary = {"links": len(links), "tracks_before": n, "tracks_after": int(out["track_id"].n_unique()),
               "interpolated_boxes": filled, "max_gap": max_gap, "base_dist": base_dist,
               "speed_slack": speed_slack, "height_ratio": height_ratio, "interpolate_gap": interpolate_gap}
    return out.sort("frame", "track_id"), summary


def _interpolate(tracks: pl.DataFrame, max_gap: int) -> tuple[pl.DataFrame, int]:
    """Linearly fill missing frames (gaps <= max_gap) inside each track."""
    extra = []
    for (tid,), g in tracks.sort("frame").group_by("track_id", maintain_order=True):
        f = g["frame"].to_numpy()
        gaps = np.flatnonzero((np.diff(f) > 1) & (np.diff(f) <= max_gap + 1))
        if len(gaps) == 0:
            continue
        b = g.select("x1", "y1", "x2", "y2").to_numpy()
        conf = g["confidence"].to_numpy()
        for k in gaps:
            missing = np.arange(f[k] + 1, f[k + 1])
            t = ((missing - f[k]) / (f[k + 1] - f[k]))[:, None]
            box = b[k] + t * (b[k + 1] - b[k])
            extra.append(pl.DataFrame({
                "frame": missing.astype(np.int32), "track_id": np.full(len(missing), tid),
                "x1": box[:, 0], "y1": box[:, 1], "x2": box[:, 2], "y2": box[:, 3],
                "confidence": np.full(len(missing), min(conf[k], conf[k + 1])),
            }, schema=tracks.schema))
    if not extra:
        return tracks, 0
    added = pl.concat(extra)
    return pl.concat([tracks, added]), len(added)
