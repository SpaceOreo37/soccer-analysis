"""Coach-facing summaries of one tracked clip with pitch positions (metres).

- **Team heatmaps:** where each team's outfield players spent their time (every box counts once,
  so it is time-weighted), blurred a little so it reads as areas, not dots.
- **Average shape:** each tracked player's average position, per team.
- **Distance covered per track:** positions smoothed over SMOOTH_S (foot points jitter, worst on
  the far side: summing raw frame-to-frame steps gives impossible numbers, ~1,250 m in 4 minutes),
  then summed in SAMPLE_S steps. Steps faster than MAX_SPEED are not counted (a jump = the track
  probably switched to another player).

A **track is not a player**: a player can be split over several tracks, and a track can swap from
one player to another. So every per-track number gets a reliability flag (see `flag_tracks`),
using only things we can see without labels.

Input: track boxes with `box_team`, `team`, `role` (teams.box_teams) and pitch_x / pitch_y.
Our own code (Apache-2.0); numpy + polars (+ OpenCV for the blur).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from soccer_analysis.calibration import PITCH_LENGTH, PITCH_WIDTH

SMOOTH_S = 1.0        # position smoothing window (s) for distances (chosen on training-clip ground truth)
SAMPLE_S = 0.2        # distance is summed in steps of this length (s)
MAX_SPEED = 10.0      # m/s; faster steps are jumps (not counted)
CLOSE_M = 1.5         # a teammate this close (smoothed foot points) = a chance for an unseen ID swap
HEAT_BIN_M = 1.0
HEAT_SIGMA_M = 2.0
MARGIN_M = 5.0


def smooth_positions(boxes: pl.DataFrame, fps: float, seconds: float = SMOOTH_S) -> pl.DataFrame:
    w = max(int(round(seconds * fps)), 1)
    return boxes.sort("track_id", "frame").with_columns(
        pl.col("pitch_x").rolling_mean(w, center=True, min_samples=1).over("track_id").alias("sx"),
        pl.col("pitch_y").rolling_mean(w, center=True, min_samples=1).over("track_id").alias("sy"),
    )


def _close_encounters(sm: pl.DataFrame, step: int) -> dict[int, int]:
    """Per track: how many times a teammate's track came within CLOSE_M (new episodes only)."""
    s = sm.filter((pl.col("frame") % step == 0) & pl.col("team").is_not_null()).select("frame", "track_id", "team", "sx", "sy")
    counts: dict[int, int] = {}
    close_prev: set[tuple[int, int]] = set()
    for (_f,), g in s.sort("frame").group_by("frame", maintain_order=True):
        ids = g["track_id"].to_numpy()
        teams = g["team"].to_numpy()
        xy = g.select("sx", "sy").to_numpy()
        d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        i, j = np.where(np.triu(d < CLOSE_M, 1) & (teams[:, None] == teams[None, :]))
        now = {(int(ids[a]), int(ids[b])) for a, b in zip(i, j)}
        for a, b in now - close_prev:
            counts[a] = counts.get(a, 0) + 1
            counts[b] = counts.get(b, 0) + 1
        close_prev = now
    return counts


def track_summary(boxes: pl.DataFrame, fps: float, n_frames: int) -> pl.DataFrame:
    """One row per track: team, role, time on screen, coverage, distance, jumps, average position,
    team_share (share of its boxes whose shirt says the same team) and close teammate encounters."""
    sm = smooth_positions(boxes, fps)
    step = max(int(round(SAMPLE_S * fps)), 1)
    rows = []
    for (tid,), g in sm.group_by("track_id", maintain_order=True):
        g = g.sort("frame")
        sample = g.filter(pl.col("frame") % step == 0)
        f = sample["frame"].to_numpy()
        xy = sample.select("sx", "sy").to_numpy()
        dist, jumps = 0.0, 0
        if len(f) > 1:
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            speed = seg / (np.diff(f) / fps)
            jump = speed > MAX_SPEED
            dist, jumps = float(seg[~jump].sum()), int(jump.sum())
        known = g.filter(pl.col("box_team").is_not_null())
        team = g["team"][0]
        rows.append({
            "track_id": int(tid), "team": team, "role": g["role"][0], "boxes": len(g),
            "first_s": round(float(g["frame"][0]) / fps, 1), "last_s": round(float(g["frame"][-1]) / fps, 1),
            "seconds": round(len(g) / fps, 1), "coverage": round(len(g) / n_frames, 3),
            "distance_m": round(dist, 1), "jumps": jumps,
            "mean_x": round(float(g["pitch_x"].mean()), 2), "mean_y": round(float(g["pitch_y"].mean()), 2),
            "team_share": round(float((known["box_team"] == team).mean()), 3) if len(known) and team else None,
        })
    out = pl.DataFrame(rows)
    enc = _close_encounters(sm, step)
    return out.with_columns(pl.col("track_id").replace_strict(enc, default=0, return_dtype=pl.Int64)
                            .alias("close_teammate")).sort("team", "distance_m", descending=[False, True], nulls_last=True)


# reliability rules (chosen on the validation clips M2 + M10, see docs/eval-results.md)
MIN_COVERAGE = 0.5     # on screen for less than half the clip: a player split over several tracks
MIN_TEAM_SHARE = 0.9   # shirt colour says another team for >10% of the track: swapped across teams
MAX_CLOSE = 10         # many close calls with teammates: same-shirt swaps are likely (colour can't see them)


def flag_tracks(summary: pl.DataFrame) -> pl.DataFrame:
    """Add `reliable` (bool) and `issue` (plain-language reason, empty when reliable)."""
    def issue(r: dict) -> str:
        why = []
        if r["role"] == "unknown" or r["team"] is None:
            why.append("team unknown")
        if r["coverage"] < MIN_COVERAGE:
            why.append(f"only {r['seconds']:.0f} s on screen: player split over several IDs")
        if r["team_share"] is not None and r["team_share"] < MIN_TEAM_SHARE:
            why.append(f"shirt colour changes ({100 * (1 - r['team_share']):.0f}% other team): ID swapped across teams")
        if r["close_teammate"] > MAX_CLOSE:
            why.append(f"{r['close_teammate']} close calls with teammates: ID swaps likely")
        return "; ".join(why)
    issues = [issue(r) for r in summary.iter_rows(named=True)]
    return summary.with_columns(pl.Series("issue", issues), pl.Series("reliable", [not i for i in issues]))


def team_heatmap(boxes: pl.DataFrame, team: str, bin_m: float = HEAT_BIN_M, sigma_m: float = HEAT_SIGMA_M,
                 length: float = PITCH_LENGTH, width: float = PITCH_WIDTH, margin: float = MARGIN_M) -> tuple[np.ndarray, tuple]:
    """Share of the team's outfield player-time per square metre (blurred). Returns (grid, extent)."""
    import cv2

    sel = boxes.filter((pl.col("box_team") == team) & (pl.col("role") != "goalkeeper"))
    xe = np.arange(-margin, length + margin + bin_m / 2, bin_m)
    ye = np.arange(-margin, width + margin + bin_m / 2, bin_m)
    grid, _, _ = np.histogram2d(sel["pitch_y"].to_numpy(), sel["pitch_x"].to_numpy(), bins=[ye, xe])
    grid = cv2.GaussianBlur(grid.astype(np.float32), (0, 0), sigma_m / bin_m)
    total = grid.sum()
    return (grid / total if total else grid), (xe[0], xe[-1], ye[-1], ye[0])
