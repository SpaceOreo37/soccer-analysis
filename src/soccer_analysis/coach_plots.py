"""Images for coaches: team heatmaps, average team shape, distance per tracked player (PNG).

Pitch: 105 x 68 m, x along the touchlines (0 = left goal line as seen from the camera), y = 0 at
the far touchline, so the pictures look like the camera view from above. Our own code
(Apache-2.0); drawing with matplotlib (Matplotlib License, BSD-compatible).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import matplotlib.patheffects  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402

from soccer_analysis.calibration import PITCH_LENGTH as L, PITCH_WIDTH as W  # noqa: E402
from soccer_analysis.coach import MARGIN_M  # noqa: E402

GRASS = "#3d7a33"
LINE = "#f2f2f2"
DPI = 150


def set_pitch_size(length: float, width: float) -> None:
    """Pitch size for the drawings (from the calibration; default 105 x 68 m)."""
    global L, W
    L, W = float(length), float(width)


def draw_pitch(ax, grass: str = GRASS, line: str = LINE) -> None:
    m = MARGIN_M
    ax.add_patch(Rectangle((-m, -m), L + 2 * m, W + 2 * m, color="#2f6328", zorder=0))
    ax.add_patch(Rectangle((0, 0), L, W, color=grass, zorder=0))
    kw = dict(fill=False, ec=line, lw=1.4, zorder=3)
    ax.add_patch(Rectangle((0, 0), L, W, **kw))
    ax.plot([L / 2, L / 2], [0, W], color=line, lw=1.4, zorder=3)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, **kw))
    for x0, d in ((0, 1), (L, -1)):
        ax.add_patch(Rectangle((min(x0, x0 + d * 16.5), W / 2 - 20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((min(x0, x0 + d * 5.5), W / 2 - 9.16), 5.5, 18.32, **kw))
        ax.add_patch(Rectangle((min(x0, x0 - d * 2.0), W / 2 - 3.66), 2.0, 7.32, **kw))
        half = np.degrees(np.arccos(5.5 / 9.15))
        start = -half if d == 1 else 180 - half
        ax.add_patch(Arc((x0 + d * 11, W / 2), 18.3, 18.3, theta1=start, theta2=start + 2 * half, ec=line, lw=1.4, zorder=3))
    ax.set_xlim(-m, L + m)
    ax.set_ylim(W + m, -m)  # y = 0 (far touchline) at the top, like the camera view
    ax.set_aspect("equal")
    ax.axis("off")


def _team_label(team: str, teams: dict) -> str:
    return f"Team {team} ({teams[team]['name']} shirts)"


def plot_heatmaps(grids: dict, extent: tuple, teams: dict, out: Path, subtitle: str) -> Path:
    """grids: team -> share of player-time per m² (coach.team_heatmap)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    vmax = max(float(np.percentile(g[g > 0], 99.5)) for g in grids.values())
    cmap = LinearSegmentedColormap.from_list("heat", ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"])
    for ax, team in zip(axes, sorted(grids)):
        draw_pitch(ax)
        g = np.ma.masked_less(grids[team], vmax * 0.06)  # leave the grass visible where they rarely went
        ax.imshow(g, extent=extent, cmap=cmap, vmin=0, vmax=vmax, alpha=0.8, zorder=2, interpolation="bilinear")
        side = teams[team].get("defends")
        arrow = f"defends the {side} goal" if side else ""
        ax.set_title(f"{_team_label(team, teams)}: {arrow}", fontsize=12)
    fig.suptitle("Where each team's outfield players spent their time (goalkeepers left out)", fontsize=14, y=0.99)
    fig.text(0.5, 0.02, subtitle + "  |  darker red = more time there", ha="center", fontsize=9, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_shape(summary: pl.DataFrame, teams: dict, out: Path, subtitle: str, min_coverage: float = 0.25) -> Path:
    """Average position of each tracked player (tracks on screen for >= min_coverage of the clip)."""
    fig, ax = plt.subplots(figsize=(11, 7.8))
    draw_pitch(ax)
    shown = summary.filter(pl.col("team").is_not_null() & (pl.col("coverage") >= min_coverage))
    for team in sorted(teams):
        t = shown.filter(pl.col("team") == team)
        if not len(t):
            continue
        colour = teams[team]["rgb"]
        out_field = t.filter(pl.col("role") == "player")
        if len(out_field):  # team centre, weighted by time on screen
            cx = float(np.average(out_field["mean_x"], weights=out_field["seconds"]))
            cy = float(np.average(out_field["mean_y"], weights=out_field["seconds"]))
            ax.scatter([cx], [cy], marker="X", s=260, color=colour, edgecolors="black", linewidths=1.5, zorder=5)
        for r in t.iter_rows(named=True):
            size = 60 + 260 * min(r["coverage"], 1.0)
            ax.scatter([r["mean_x"]], [r["mean_y"]], s=size, color=colour, edgecolors="black",
                       linewidths=2.0 if r["reliable"] else 0.8, hatch=None if r["reliable"] else "////", zorder=6)
            label = f"{r['track_id']}" + (" GK" if r["role"] == "goalkeeper" else "")
            ax.annotate(label, (r["mean_x"], r["mean_y"]), xytext=(7, -7), textcoords="offset points", fontsize=8.5,
                        color="white", zorder=7, fontweight="bold",
                        path_effects=[matplotlib.patheffects.withStroke(linewidth=2.5, foreground="black")])
        ax.scatter([], [], s=120, color=colour, edgecolors="black", label=_team_label(team, teams)
                   + (f", defends {teams[team]['defends']}" if teams[team].get("defends") else ""))
    ax.scatter([], [], marker="X", s=150, color="#bbbbbb", edgecolors="black", label="team centre (outfield)")
    ax.scatter([], [], s=120, color="#bbbbbb", hatch="////", edgecolors="black", linewidths=0.8,
               label="hatched = ID not trustworthy (see distance chart)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9, frameon=False)
    ax.set_title("Average team shape: each player's average position (numbers = track IDs)", fontsize=13)
    hidden = len(summary.filter(pl.col("team").is_not_null())) - len(shown)
    fig.text(0.5, 0.015, f"{subtitle}  |  bigger dot = longer on screen; {hidden} short tracks (< {min_coverage:.0%} of the clip) "
             "not shown", ha="center", fontsize=8.5, color="#444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_distances(summary: pl.DataFrame, teams: dict, out: Path, subtitle: str, min_seconds: float = 30.0) -> Path:
    """Horizontal bars: distance per track, grouped by team; unreliable ones hatched with the reason."""
    rows = summary.filter(pl.col("team").is_not_null() & (pl.col("seconds") >= min_seconds))
    rows = rows.sort(["team", "distance_m"], descending=[False, True])
    n = len(rows)
    fig, ax = plt.subplots(figsize=(15, 0.36 * n + 2.2))
    y = np.arange(n)[::-1]
    vmax = float(rows["distance_m"].max()) if n else 1.0
    for yi, r in zip(y, rows.iter_rows(named=True)):
        colour = teams[r["team"]]["rgb"]
        ax.barh(yi, r["distance_m"], color=colour, edgecolor="black", lw=0.8,
                hatch=None if r["reliable"] else "///", alpha=1.0 if r["reliable"] else 0.55)
        per_min = r["distance_m"] / max(r["seconds"] / 60, 1e-9)
        text = f"{r['distance_m']:.0f} m  ({per_min:.0f} m/min, {r['seconds'] / 60:.1f} min on screen)"
        ax.text(r["distance_m"] + vmax * 0.01, yi, text, va="center", fontsize=8.5)
        if not r["reliable"]:
            ax.text(vmax * 2.0, yi, "⚠ " + r["issue"], va="center", fontsize=7.8, color="#b00000")
    labels = [f"{_short(r['team'], teams)} #{r['track_id']}" + (" GK" if r["role"] == "goalkeeper" else "")
              for r in rows.iter_rows(named=True)]
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, vmax * 3.9)
    ax.set_xticks(np.arange(0, vmax * 1.05, 100))
    ax.set_xlabel("distance covered (m)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Distance covered per tracked player (hatched = number not trustworthy, reason on the right)", fontsize=12)
    hidden = len(summary.filter(pl.col("team").is_not_null())) - n
    fig.text(0.01, 0.01, f"{subtitle}  |  {hidden} tracks under {min_seconds:.0f} s not shown. A track is one ID from the "
             "tracker, not always one player: IDs can swap between players and one player can get several IDs.",
             fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def _short(team: str, teams: dict) -> str:
    return f"{team} ({teams[team]['name']})"

