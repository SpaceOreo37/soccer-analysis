"""Team assignment from shirt colours (no labels needed).

Input: tracks (tracks.parquet, with pitch_x / pitch_y when a calibration was used) and the
shirt-colour histograms (appearance.parquet, see appearance.py).

How:
1. Average each track's shirt histograms (only boxes that have one).
2. Find the two shirt colours shared by the most tracks: every track gets a "mass" = number of
   coloured boxes of the tracks with a similar shirt (Bhattacharyya distance < SEED_DIST). The
   heaviest track seeds team A; the heaviest track with a clearly different shirt seeds team B.
   (A plain "two most different tracks" start would pick the goalkeepers.)
3. Refine like k-means: each track joins the closer team colour, team colours are re-averaged
   (weighted by coloured boxes), repeated until nothing changes.
4. Tracks whose shirt is far from both teams (> ODD_DIST) are odd ones out. In each half, the odd
   shirt with the most boxes x oddness (plus tracks with the same shirt) is that half's **goalkeeper**, given
   to the team whose players are on average nearer that goal. Other odd tracks are **unknown** (a
   referee, or a track mixing several people).

Team names "A"/"B" are arbitrary (A = the colour with the most tracks). Our own code
(Apache-2.0), numpy + polars only.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from soccer_analysis.appearance import bhattacharyya
from soccer_analysis.calibration import PITCH_LENGTH
from soccer_analysis.stitch import _colour_columns, attach_colour

MIN_BOXES = 25        # coloured boxes needed to help find the team colours (1 s at 25 fps)
MIN_ASSIGN = 5        # fewer coloured boxes -> team unknown
SEED_DIST = 0.3       # "similar shirt" when looking for the team colours
BOX_WINDOW = 75       # per-box team: shirt colour averaged over this many boxes of the track (3 s;
                      # chosen on the validation clips: right team for 93% / 97.5% of boxes vs 81% / 89%
                      # when a whole track gets one team, because some tracks swap between teams)
ODD_DIST = 0.5        # farther than this from both team colours -> goalkeeper / unknown


def track_colours(tracks: pl.DataFrame, appearance: pl.DataFrame) -> pl.DataFrame:
    """Per track: boxes, coloured (boxes with a histogram), mean position, mean histogram c00.."""
    df = attach_colour(tracks, appearance)
    cols = _colour_columns(df)
    pos = [pl.col("pitch_x").mean().alias("mean_x"), pl.col("pitch_y").mean().alias("mean_y")] \
        if "pitch_x" in df.columns else []
    return (df.group_by("track_id")
              .agg([pl.len().alias("boxes"), pl.col("c00").is_not_null().sum().alias("coloured"), *pos,
                    *[pl.col(c).mean() for c in cols]])
              .sort("track_id"))


def _weighted_centre(h: np.ndarray, w: np.ndarray) -> np.ndarray:
    c = (h * w[:, None]).sum(0)
    return c / max(c.sum(), 1e-9)


def assign_teams(tracks: pl.DataFrame, appearance: pl.DataFrame,
                 pitch_length: float = PITCH_LENGTH) -> tuple[pl.DataFrame, dict]:
    """Returns (per-track table with team "A"/"B"/None, role player|goalkeeper|unknown,
    colour_dist = distance to its team's colour, and info: the two team colours)."""
    tc = track_colours(tracks, appearance)
    cols = [c for c in tc.columns if c.startswith("c") and c[1:].isdigit()]
    h = np.nan_to_num(tc.select(cols).to_numpy().astype(np.float64))
    n = tc["coloured"].to_numpy().astype(np.float64)

    fit = n >= MIN_BOXES
    if fit.sum() < 2:
        raise ValueError("not enough tracks with shirt colours to find two teams")
    hf, nf = h[fit], n[fit]
    d = bhattacharyya(hf[:, None, :], hf[None, :, :])
    mass = ((d < SEED_DIST) * nf[None, :]).sum(1)
    a = int(np.argmax(mass))
    # many tracks x clearly different shirt: a big group beats a lone goalkeeper with an odder shirt
    other = mass * np.where(d[a] > SEED_DIST, d[a], 0.0)
    if other.max() <= 0:
        raise ValueError("found only one shirt colour")
    b = int(np.argmax(other))
    centres = np.stack([hf[a], hf[b]])
    for _ in range(50):
        dist = bhattacharyya(hf[:, None, :], centres[None])          # (tracks, 2)
        label = dist.argmin(1)
        member = dist.min(1) <= ODD_DIST
        new = np.stack([_weighted_centre(hf[(label == k) & member], nf[(label == k) & member]) for k in (0, 1)])
        if np.allclose(new, centres):
            break
        centres = new
    # team A = the colour with more coloured boxes
    dist = bhattacharyya(h[:, None, :], centres[None])
    label = dist.argmin(1)
    member = (dist.min(1) <= ODD_DIST) & fit
    if nf.sum() and n[member & (label == 1)].sum() > n[member & (label == 0)].sum():
        centres, dist, label = centres[::-1], dist[:, ::-1], 1 - label

    team = np.where(label == 0, "A", "B").astype(object)
    role = np.full(len(tc), "player", dtype=object)
    odd = dist.min(1) > ODD_DIST
    few = n < MIN_ASSIGN
    has_pos = "mean_x" in tc.columns
    mx = tc["mean_x"].to_numpy() if has_pos else np.full(len(tc), np.nan)
    my = tc["mean_y"].to_numpy() if has_pos else np.full(len(tc), np.nan)
    # which team defends which goal: the team whose players are on average nearer x = 0 defends the left goal
    team_x = {}
    for k, name in enumerate("AB"):
        sel = (label == k) & ~odd & ~few & np.isfinite(mx)
        team_x[name] = float(np.average(mx[sel], weights=n[sel])) if sel.any() and n[sel].sum() else np.nan
    left_team = "A" if not (team_x["A"] > team_x["B"]) else "B"
    right_team = "B" if left_team == "A" else "A"
    # goalkeepers: per half, the odd shirt colour with the most boxes (and tracks with a similar shirt)
    is_gk = np.zeros(len(tc), dtype=bool)
    for side_team, in_half in ((left_team, mx < pitch_length / 2), (right_team, mx >= pitch_length / 2)):
        cand = np.where(odd & ~few & in_half)[0]
        if len(cand) == 0:
            continue
        # clearly odd shirt x many boxes: a mixed track (keeper + outfield players) has a shirt only
        # just past the limit, the real keeper's track is far past it
        seed = cand[np.argmax(n[cand] * (dist.min(1)[cand] - ODD_DIST))]
        if n[seed] < MIN_BOXES:
            continue
        same = cand[bhattacharyya(h[cand], h[seed][None]) < SEED_DIST]
        is_gk[same] = True
        team[same] = side_team
        role[same] = "goalkeeper"
    rest = (odd | few) & ~is_gk
    role[rest], team[rest] = "unknown", None
    out = tc.select("track_id", "boxes", "coloured", *(["mean_x", "mean_y"] if has_pos else [])).with_columns(
        pl.Series("team", list(team), dtype=pl.String),
        pl.Series("role", list(role), dtype=pl.String),
        pl.Series("colour_dist", dist.min(1).round(3)),
    )
    info = {"centres": {"A": centres[0], "B": centres[1]}, "mean_x": team_x, "left_goal_team": left_team}
    return out, info


def box_teams(tracks: pl.DataFrame, appearance: pl.DataFrame, track_table: pl.DataFrame, info: dict,
              window: int = BOX_WINDOW) -> pl.DataFrame:
    """Team per track box ("box_team": A / B, or None for odd shirts such as goalkeepers), from the
    shirt colour averaged over `window` boxes of the same track (boxes without a colour take their
    neighbours'). Also adds the track's own team and role."""
    df = attach_colour(tracks, appearance).sort("track_id", "frame")
    cols = _colour_columns(df)
    df = df.with_columns([pl.col(c).rolling_mean(window, center=True, min_samples=1).over("track_id") for c in cols])
    df = df.with_columns([pl.col(c).forward_fill().backward_fill().over("track_id") for c in cols])
    h = np.nan_to_num(df.select(cols).to_numpy().astype(np.float64))
    centres = np.stack([info["centres"]["A"], info["centres"]["B"]])
    d = bhattacharyya(h[:, None, :], centres[None])
    known = (h.sum(1) > 0) & (d.min(1) <= ODD_DIST)
    team = np.where(known, np.where(d.argmin(1) == 0, "A", "B"), None)
    df = df.drop(cols).with_columns(pl.Series("box_team", list(team), dtype=pl.String))
    # a player track's team = the team of most of its boxes (more robust than its average shirt)
    major = (df.filter(pl.col("box_team").is_not_null()).group_by("track_id")
               .agg(pl.col("box_team").mode().sort().first().alias("major")))
    tt = (track_table.select("track_id", "team", "role").join(major, on="track_id", how="left")
          .with_columns(pl.when(pl.col("role") == "player").then(pl.coalesce("major", "team"))
                        .otherwise(pl.col("team")).alias("team")).drop("major"))
    return df.join(tt, on="track_id", how="left")


# --- colour names for the report -------------------------------------------------------------

_HUE_NAMES = [(10, "red"), (22, "orange"), (35, "yellow"), (85, "green"), (100, "cyan"), (130, "blue"),
              (150, "purple"), (170, "pink"), (181, "red")]


def histogram_rgb(hist: np.ndarray) -> tuple[float, float, float]:
    """Approximate shirt colour (RGB 0-1) of a 28-bin histogram, for drawing a swatch."""
    import cv2
    from soccer_analysis.appearance import N_GREY, N_HUE, N_SAT

    colours = []
    for k in range(N_HUE * N_SAT):
        hue_bin, sat_bin = divmod(k, N_SAT)
        colours.append(((hue_bin + 0.5) * 180 / N_HUE, 110 if sat_bin == 0 else 210, 200))
    for g in range(N_GREY):
        colours.append((0, 0, (g + 0.5) * 256 / N_GREY))
    hsv = np.uint8(np.round(np.array(colours)))[None]
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0].astype(np.float64) / 255
    return tuple(float(v) for v in rgb[int(np.argmax(hist))])  # the main colour


def colour_name(hist: np.ndarray) -> str:
    from soccer_analysis.appearance import N_HUE, N_SAT

    k = int(np.argmax(hist))
    if k >= N_HUE * N_SAT:
        return ["black", "dark grey", "light grey", "white"][k - N_HUE * N_SAT]
    hue = (k // N_SAT + 0.5) * 180 / N_HUE
    name = next(name for limit, name in _HUE_NAMES if hue < limit)
    return name if k % N_SAT else f"light {name}"
