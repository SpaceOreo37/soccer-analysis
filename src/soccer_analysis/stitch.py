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

Optional **shirt colour** (appearance.py; `colour=True` in track.py):
5. Before joining, each track is **split where its shirt colour suddenly changes**, which is a
   sign of an ID swap: the mean colour of the `COLOUR_WINDOW` described boxes before a frame
   is compared with the mean after it; peaks above `SPLIT_DIST` become cut points.
6. Joins are only allowed between tracks whose end/start colours are within `LINK_DIST`.
8. **Hole merging** (`hole_max` > 0): OC-SORT sometimes keeps a player's track alive through a
   pause while a short second track covers the pause; the player then "flickers" between two
   IDs. A short track lying entirely inside a gap of a longer track, close to it at both ends
   (and similar in colour), is given the longer track's ID.
9. **Gap-filled duplicates** (`filled_dup_iou` > 0): a filled box that overlaps a real
   detection of *another* track in the same frame is dropped (it was a guess, and the player
   was actually tracked by the other track there).
7. Optional second pass for **long gaps** (`long_gap` > `max_gap`): the same matching for
   gaps between max_gap and long_gap frames, with its own distance and colour limits; the end
   speed is only trusted for `LONG_MOMENTUM` frames. Long gaps aren't filled with boxes.

Optional **pitch metres** (`metres=True`, needs `pitch_x`/`pitch_y` columns from a calibration,
see calibration.py): positions are foot points on the pitch, and the distance limits are in
metres and metres per second (the `*_M` constants). Foot points on the far side are noisy in
depth (one pixel there is ~0.5 m), so a track's end/start position and speed come from a
straight-line fit over its last/first `VELOCITY_FRAMES` frames. Or keep box heights and add a
**metre veto** (`veto_base_m` > 0) that refuses links too far apart on the pitch.
Both are off by default: on SoccerTrack v2 (8 non-test clips) metres scored 40.7-41.6 vs 42.4
in box heights, and any veto tight enough to matter lowered the score. Tracks end and start
exactly when a player is partly hidden, and those foot points are worse (90th percentile
1.4-1.8 m vs 0.8-1.1 m mid-track), so metre limits refuse correct links. Box heights are very
forgiving in depth on the far side, which turns out to be what's needed.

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
COLOUR_WINDOW = 10    # described boxes averaged on each side of a possible cut / at a track end
SPLIT_DIST = 0.4      # colour change (Bhattacharyya distance) that splits a track
LINK_DIST = 0.6       # max colour distance between two tracks that may be joined
# Second, long-gap pass (gaps of MAX_GAP+1 .. LONG_GAP frames); LONG_GAP = 0 turns it off.
LONG_GAP = 250       # frames (10 s); tuned on the 8 non-test SoccerTrack clips
LONG_BASE_DIST = 2.0
LONG_SPEED_SLACK = 1.0
LONG_LINK_DIST = 0.6
LONG_MOMENTUM = 25    # frames of end speed used to predict across a long gap
# Hole merging: a short track that lies entirely inside a gap of another track (and lines up with
# it at both ends) gets that track's ID. 0 = off.
HOLE_MAX = 0          # longest hole (frames) that may be filled this way
HOLE_BASE_DIST = 1.0  # box heights allowed at each end with no time gap
HOLE_SPEED_SLACK = 1.5
# The same limits in pitch metres (used when the tracks have pitch_x/pitch_y): metres allowed
# with no gap, and extra metres per second of gap.
BASE_DIST_M = 1.5
SPEED_SLACK_M = 3.0
LONG_BASE_DIST_M = 4.0
LONG_SPEED_SLACK_M = 2.0
HOLE_BASE_DIST_M = 2.0
HOLE_SPEED_SLACK_M = 3.0
# Image distances + a metre veto (veto_base_m > 0, needs pitch_x/pitch_y): a link is also refused
# if the pitch positions are more than veto_base_m + veto_slack_m * gap seconds apart.
VETO_BASE_M = 0.0     # 0 = off
VETO_SLACK_M = 4.0
# Drop gap-filled (interpolated) boxes that overlap a real box of another track (IoU above this);
# 0 = keep them all.
FILLED_DUP_IOU = 0.0


def attach_colour(tracks: pl.DataFrame, appearance: pl.DataFrame) -> pl.DataFrame:
    """Add the shirt-colour histogram columns (c00..) to each track box that is a detection.

    Track boxes are the detection boxes themselves, so they're matched on frame + exact box.
    Boxes without a histogram (interpolated, too small) get nulls."""
    keys = ["frame", "x1", "y1", "x2", "y2"]
    colours = appearance.drop("pixels").unique(subset=keys, keep="first")
    return tracks.join(colours, on=keys, how="left")


def _colour_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if len(c) == 3 and c[0] == "c" and c[1:].isdigit()]


def split_on_colour_change(tracks: pl.DataFrame, window: int = COLOUR_WINDOW,
                           threshold: float = SPLIT_DIST) -> tuple[pl.DataFrame, int]:
    """Cut tracks where the shirt colour changes (likely ID swaps). Returns (tracks, cuts)."""
    from soccer_analysis.appearance import bhattacharyya

    cols = _colour_columns(tracks)
    next_id = int(tracks["track_id"].max()) + 1
    pieces, n_cuts = [], 0
    for (tid,), g in tracks.sort("frame").group_by("track_id", maintain_order=True):
        has = g.filter(pl.col(cols[0]).is_not_null())
        n = len(has)
        if n < 2 * window:
            pieces.append(g)
            continue
        hist = has.select(cols).to_numpy()
        frames = has["frame"].to_numpy()
        csum = np.vstack([np.zeros((1, hist.shape[1])), np.cumsum(hist, axis=0)])
        idx = np.arange(window, n - window + 1)
        before = (csum[idx] - csum[idx - window]) / window
        after = (csum[idx + window] - csum[idx]) / window
        d = bhattacharyya(before, after)
        cuts: list[int] = []
        for k in np.argsort(-d):
            if d[k] < threshold:
                break
            if all(abs(idx[k] - c) >= window for c in cuts):
                cuts.append(int(idx[k]))
        if not cuts:
            pieces.append(g)
            continue
        cut_frames = np.sort(frames[cuts])
        segment = np.searchsorted(cut_frames, g["frame"].to_numpy(), side="right")
        new_ids = np.where(segment == 0, tid, next_id + segment - 1)
        next_id += len(cut_frames)
        n_cuts += len(cut_frames)
        pieces.append(g.with_columns(pl.Series("track_id", new_ids, dtype=g["track_id"].dtype)))
    return pl.concat(pieces), n_cuts


def _foot(df: pl.DataFrame) -> np.ndarray:
    return np.stack([((df["x1"] + df["x2"]) / 2).to_numpy(), df["y2"].to_numpy()], axis=1)


def _positions(df: pl.DataFrame, metres: bool) -> tuple[np.ndarray, np.ndarray]:
    """(positions (N, 2), distance unit (N,)): pitch metres and 1, or image foot points and box heights."""
    if metres:
        return df.select("pitch_x", "pitch_y").to_numpy().astype(np.float64), np.ones(len(df))
    return _foot(df), (df["y2"] - df["y1"]).to_numpy()


def _line_fit(frames: np.ndarray, pos: np.ndarray, at: int) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares straight line through (frame, position): (position at frame `at`, velocity per frame)."""
    if len(frames) < 2 or frames[-1] == frames[0]:
        return pos.mean(axis=0), np.zeros(2)
    t = frames - frames.mean()
    vel = (t[:, None] * (pos - pos.mean(axis=0))).sum(axis=0) / (t ** 2).sum()
    return pos.mean(axis=0) + vel * (at - frames.mean()), vel


def _find_links(tracks: pl.DataFrame, cols: list[str], fps: float, min_gap: int, max_gap: int, base_dist: float,
                speed_slack: float, height_ratio: float, link_dist: float, colour_window: int,
                momentum_frames: int | None, metres: bool = False,
                veto: tuple[float, float] | None = None) -> dict:
    """Best one-to-one links {ending track: starting track} for gaps in [min_gap, max_gap] frames.

    The predicted position uses the end speed for at most `momentum_frames` frames (None = the
    whole gap): over a long gap a player doesn't keep running in a straight line.
    `veto` = (base metres, metres per second): with image distances, also reject links whose
    pitch positions (pitch_x/pitch_y) are further apart than this (see VETO_* below)."""
    from soccer_analysis.appearance import bhattacharyya

    ids, ends, starts, end_col, start_col, end_m, start_m = [], [], [], [], [], [], []
    for (tid,), g in tracks.sort("track_id", "frame").group_by("track_id", maintain_order=True):
        if cols:
            has = g.filter(pl.col(cols[0]).is_not_null()).select(cols).to_numpy()
            end_col.append(has[-colour_window:].mean(axis=0) if len(has) else None)
            start_col.append(has[:colour_window].mean(axis=0) if len(has) else None)
        feet, unit = _positions(g, metres)
        frames = g["frame"].to_numpy()
        h = (g["y2"] - g["y1"]).to_numpy()
        tail = slice(max(0, len(g) - VELOCITY_FRAMES), len(g))
        head = slice(0, VELOCITY_FRAMES)
        if metres:  # noisy single-frame positions: fit a line over the end / start frames
            p_end, vel = _line_fit(frames[tail], feet[tail], frames[-1])
            p_start, _ = _line_fit(frames[head], feet[head], frames[0])
        else:
            span = frames[tail][-1] - frames[tail][0]
            vel = (feet[tail][-1] - feet[tail][0]) / span if span > 0 else np.zeros(2)
            p_end, p_start = feet[-1], feet[0]
        if veto is not None and not metres:
            pm, _ = _positions(g, True)
            pe, ve = _line_fit(frames[tail], pm[tail], frames[-1])
            ps, _ = _line_fit(frames[head], pm[head], frames[0])
            end_m.append((pe, ve))
            start_m.append(ps)
        ids.append(tid)
        ends.append((frames[-1], p_end, vel, np.median(h[tail]), np.median(unit[tail])))
        starts.append((frames[0], p_start, np.median(h[head]), np.median(unit[head])))

    n = len(ids)
    cost = np.full((n, n), np.inf)
    for i, (f_end, p_end, vel, h_end, u_end) in enumerate(ends):
        for j, (f_start, p_start, h_start, u_start) in enumerate(starts):
            gap = f_start - f_end
            if i == j or gap < min_gap or gap > max_gap:
                continue
            if max(h_end, h_start) / max(min(h_end, h_start), 1e-6) > height_ratio:
                continue
            predicted = p_end + vel * (gap if momentum_frames is None else min(gap, momentum_frames))
            dist = np.linalg.norm(p_start - predicted) / ((u_end + u_start) / 2)
            if dist > base_dist + speed_slack * gap / fps:
                continue
            if end_m:
                steps = gap if momentum_frames is None else min(gap, momentum_frames)
                d_m = np.linalg.norm(start_m[j] - (end_m[i][0] + end_m[i][1] * steps))
                if d_m > veto[0] + veto[1] * gap / fps:
                    continue
            if cols and end_col[i] is not None and start_col[j] is not None:
                if float(bhattacharyya(end_col[i], start_col[j])) > link_dist:
                    continue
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
    return links


def _apply_links(tracks: pl.DataFrame, links: dict) -> pl.DataFrame:
    """Follow chains: every track gets the ID of the first track in its chain."""
    if not links:
        return tracks
    has_prev = set(links.values())
    new_id = {}
    for tid in tracks["track_id"].unique().to_list():
        if tid in has_prev:
            continue
        cur = tid
        while True:
            new_id[cur] = tid
            if cur not in links:
                break
            cur = links[cur]
    return tracks.with_columns(pl.col("track_id").replace_strict(new_id))


def stitch_tracks(tracks: pl.DataFrame, fps: float, max_gap: int = MAX_GAP, base_dist: float | None = None,
                  speed_slack: float | None = None, height_ratio: float = HEIGHT_RATIO,
                  interpolate_gap: int = INTERPOLATE_GAP, colour_window: int = COLOUR_WINDOW,
                  split_dist: float = SPLIT_DIST, link_dist: float = LINK_DIST,
                  long_gap: int = LONG_GAP, long_base_dist: float | None = None,
                  long_speed_slack: float | None = None, long_link_dist: float = LONG_LINK_DIST,
                  long_momentum: int = LONG_MOMENTUM, hole_max: int = HOLE_MAX,
                  hole_base_dist: float | None = None, hole_speed_slack: float | None = None,
                  filled_dup_iou: float = FILLED_DUP_IOU, metres: bool = False,
                  veto_base_m: float = VETO_BASE_M, veto_slack_m: float = VETO_SLACK_M) -> tuple[pl.DataFrame, dict]:
    """Return (tracks with joined IDs, summary). Input columns: frame, track_id, x1, y1, x2, y2, ...
    If the input has colour columns (attach_colour), tracks are first split at colour changes
    and joins are limited to similar colours; the colour columns are dropped from the output.
    A second pass (if long_gap > max_gap) joins gaps of max_gap+1 .. long_gap frames.
    `metres`: measure distances in pitch metres (needs pitch_x/pitch_y columns) instead of box
    heights. Distance limits left at None get the defaults for the chosen unit (BASE_DIST or
    BASE_DIST_M, ...)."""
    has_pitch = "pitch_x" in tracks.columns and "pitch_y" in tracks.columns
    if metres and not has_pitch:
        raise ValueError("metres=True needs pitch_x/pitch_y columns (a pitch calibration)")
    veto = (veto_base_m, veto_slack_m) if veto_base_m > 0 and has_pitch and not metres else None
    if metres and tracks["pitch_x"].null_count():
        raise ValueError("pitch_x/pitch_y must be set on every track box")

    def pick(value, image_default, metre_default):
        return value if value is not None else (metre_default if metres else image_default)

    base_dist = pick(base_dist, BASE_DIST, BASE_DIST_M)
    speed_slack = pick(speed_slack, SPEED_SLACK, SPEED_SLACK_M)
    long_base_dist = pick(long_base_dist, LONG_BASE_DIST, LONG_BASE_DIST_M)
    long_speed_slack = pick(long_speed_slack, LONG_SPEED_SLACK, LONG_SPEED_SLACK_M)
    hole_base_dist = pick(hole_base_dist, HOLE_BASE_DIST, HOLE_BASE_DIST_M)
    hole_speed_slack = pick(hole_speed_slack, HOLE_SPEED_SLACK, HOLE_SPEED_SLACK_M)
    if len(tracks) == 0:
        return tracks.drop(_colour_columns(tracks) + (["pitch_x", "pitch_y"] if has_pitch else [])), {"links": 0}
    cols = _colour_columns(tracks)
    n_cuts = 0
    if cols:
        tracks, n_cuts = split_on_colour_change(tracks, colour_window, split_dist)
    n_before = int(tracks["track_id"].n_unique())
    links = _find_links(tracks, cols, fps, 1, max_gap, base_dist, speed_slack, height_ratio, link_dist,
                        colour_window, momentum_frames=None, metres=metres, veto=veto)
    tracks = _apply_links(tracks, links)
    long_links = {}
    if long_gap > max_gap:
        long_links = _find_links(tracks, cols, fps, max_gap + 1, long_gap, long_base_dist, long_speed_slack,
                                 height_ratio, long_link_dist, colour_window, momentum_frames=long_momentum,
                                 metres=metres, veto=veto)
        tracks = _apply_links(tracks, long_links)
    holes = 0
    if hole_max > 0:
        tracks, holes = _merge_holes(tracks, cols, fps, hole_max, hole_base_dist, hole_speed_slack, link_dist,
                                     colour_window, metres)
    out = tracks.drop(cols + (["pitch_x", "pitch_y"] if has_pitch else []))  # track.py re-maps every box

    filled = dropped = 0
    if interpolate_gap > 0 and (links or long_links or holes):
        out, added = _interpolate(out, interpolate_gap)
        if filled_dup_iou > 0 and len(added):
            added, dropped = _drop_filled_duplicates(out, added, filled_dup_iou)
        filled = len(added)
        out = pl.concat([out, added]) if len(added) else out
    summary = {"units": "metres" if metres else "box heights",
               "metre_veto": list(veto) if veto else None, "links": len(links), "long_links": len(long_links), "hole_merges": holes,
               "filled_duplicates_dropped": dropped, "tracks_before": n_before,
               "tracks_after": int(out["track_id"].n_unique()),
               "interpolated_boxes": filled, "max_gap": max_gap, "base_dist": base_dist,
               "speed_slack": speed_slack, "height_ratio": height_ratio, "interpolate_gap": interpolate_gap,
               "long_gap": long_gap,
               **({"long_base_dist": long_base_dist, "long_speed_slack": long_speed_slack,
                   "long_link_dist": long_link_dist, "long_momentum": long_momentum} if long_gap > max_gap else {}),
               **({"hole_max": hole_max, "hole_base_dist": hole_base_dist, "hole_speed_slack": hole_speed_slack}
                  if hole_max > 0 else {}),
               "filled_dup_iou": filled_dup_iou,
               "colour": bool(cols), "colour_cuts": n_cuts,
               **({"colour_window": colour_window, "split_dist": split_dist, "link_dist": link_dist} if cols else {})}
    return out.sort("frame", "track_id"), summary


def _merge_holes(tracks: pl.DataFrame, cols: list[str], fps: float, max_hole: int, base_dist: float,
                 speed_slack: float, link_dist: float, colour_window: int,
                 metres: bool = False) -> tuple[pl.DataFrame, int]:
    """Give a short track the ID of a longer track whose gap it fills (see step 8). Greedy, best first."""
    from soccer_analysis.appearance import bhattacharyya

    info = {}
    for (tid,), g in tracks.sort("frame").group_by("track_id", maintain_order=True):
        colour = None
        if cols:
            has = g.filter(pl.col(cols[0]).is_not_null()).select(cols).to_numpy()
            colour = has.mean(axis=0) if len(has) else None
        feet, unit = _positions(g, metres)
        info[tid] = {"frames": g["frame"].to_numpy(), "feet": feet, "h": unit, "colour": colour, "g": g}
    candidates = []
    for b, B in info.items():
        b0, b1 = B["frames"][0], B["frames"][-1]
        if b1 - b0 + 1 > max_hole:
            continue
        for a, A in info.items():
            if a == b or A["frames"][0] >= b0 or A["frames"][-1] <= b1:
                continue
            k = int(np.searchsorted(A["frames"], b0))
            if k == 0 or k >= len(A["frames"]) or A["frames"][k] <= b1:
                continue  # A has frames inside B's span: not a hole
            hole = A["frames"][k] - A["frames"][k - 1] - 1
            if hole > max_hole:
                continue
            gap_in, gap_out = b0 - A["frames"][k - 1], A["frames"][k] - b1
            h_in = (A["h"][k - 1] + B["h"][0]) / 2
            h_out = (A["h"][k] + B["h"][-1]) / 2
            d_in = np.linalg.norm(A["feet"][k - 1] - B["feet"][0]) / h_in
            d_out = np.linalg.norm(A["feet"][k] - B["feet"][-1]) / h_out
            if d_in > base_dist + speed_slack * gap_in / fps or d_out > base_dist + speed_slack * gap_out / fps:
                continue
            if A["colour"] is not None and B["colour"] is not None and \
                    float(bhattacharyya(A["colour"], B["colour"])) > link_dist:
                continue
            candidates.append((d_in + d_out, b, a))
    merged: dict = {}
    taken_frames = {tid: set(I["frames"].tolist()) for tid, I in info.items()}
    for _, b, a in sorted(candidates):
        if b in merged or a in merged:
            continue
        root = a
        while root in merged:
            root = merged[root]
        if taken_frames[root] & taken_frames[b]:
            continue
        merged[b] = root
        taken_frames[root] |= taken_frames[b]
    if not merged:
        return tracks, 0

    def final(tid):
        while tid in merged:
            tid = merged[tid]
        return tid

    mapping = {tid: final(tid) for tid in info}
    return tracks.with_columns(pl.col("track_id").replace_strict(mapping)), len(merged)


def _drop_filled_duplicates(real: pl.DataFrame, added: pl.DataFrame, iou_threshold: float) -> tuple[pl.DataFrame, int]:
    """Drop filled boxes overlapping (IoU > threshold) a real box of another track in the same frame."""
    pairs = added.with_row_index("_row").join(
        real.select("frame", pl.col("track_id").alias("_tid"), pl.col("x1").alias("_x1"), pl.col("y1").alias("_y1"),
                    pl.col("x2").alias("_x2"), pl.col("y2").alias("_y2")),
        on="frame").filter(pl.col("track_id") != pl.col("_tid"))
    iw = (pl.min_horizontal("x2", "_x2") - pl.max_horizontal("x1", "_x1")).clip(lower_bound=0)
    ih = (pl.min_horizontal("y2", "_y2") - pl.max_horizontal("y1", "_y1")).clip(lower_bound=0)
    area = (pl.col("x2") - pl.col("x1")) * (pl.col("y2") - pl.col("y1"))
    area2 = (pl.col("_x2") - pl.col("_x1")) * (pl.col("_y2") - pl.col("_y1"))
    bad = pairs.with_columns((iw * ih / (area + area2 - iw * ih)).alias("_iou")) \
        .filter(pl.col("_iou") > iou_threshold)["_row"].unique()
    keep = added.with_row_index("_row").filter(~pl.col("_row").is_in(bad.implode())).drop("_row")
    return keep, len(added) - len(keep)


def _interpolate(tracks: pl.DataFrame, max_gap: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Linearly fill missing frames (gaps <= max_gap) inside each track. Returns (tracks, added rows)."""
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
        return tracks, tracks.clear()
    return tracks, pl.concat(extra)
