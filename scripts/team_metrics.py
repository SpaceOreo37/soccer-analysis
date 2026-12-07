"""Team metrics without player IDs for one tracked clip: team position, defensive line height,
width, depth, compactness and distance between lines, over time. Charts (PNG) + numbers (CSV/JSON).

Needs a run folder with pitch positions (tracked with a calibration) and shirt colours
(appearance.parquet). Every box gets a team from its shirt colour; the metrics are measured per
frame from the boxes of each team, so ID swaps don't matter. Mac, seconds, no GPU, no video.

    uv run python scripts/team_metrics.py \
        --run-dir outputs/eval/soccertrack-v2/rfdetr-medium-st2-tiling-auto-pitchm-ocsort-stitch-colour-gated-thr0.7/128057 \
        --name "M7 (SoccerTrack v2 128057)" --out outputs/team/128057 \
        --gt outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto/gt/128057.txt --frame-base 0 \
        --calib configs/calib/soccertrack-v2/128057.json

--gt (labelled clips only) adds a check: the same metrics from the labelled players' true
positions, drawn dashed on the charts and compared second by second (check.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from soccer_analysis import team_metrics as tm  # noqa: E402
from soccer_analysis.calibration import load_pitch_map  # noqa: E402
from soccer_analysis.tables import read_json  # noqa: E402
from soccer_analysis.teams import assign_teams, box_teams, colour_name, histogram_rgb  # noqa: E402

DPI = 150


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", default="")
    p.add_argument("--gt", type=Path, help="MOT ground truth for a check (labelled clips only)")
    p.add_argument("--frame-base", type=int, default=1, help="first frame number in --gt (SoccerTrack v2: 0)")
    p.add_argument("--calib", type=Path, help="pitch calibration, to map --gt boxes to metres")
    a = p.parse_args()

    tracks = pl.read_parquet(a.run_dir / "tracks.parquet")
    if "pitch_x" not in tracks.columns:
        raise SystemExit("tracks.parquet has no pitch positions: track with a calibration")
    appearance = pl.read_parquet(a.run_dir / "appearance.parquet")
    fps = float(read_json(a.run_dir / "detect.json")["video"]["fps"])
    calib_info = read_json(a.run_dir / "track.json").get("calibration") or {}
    length, width = tuple(calib_info.get("pitch_size") or (105.0, 68.0))

    table, info = assign_teams(tracks, appearance, pitch_length=length)
    boxes = box_teams(tracks, appearance, table, info)
    defends = {t: ("left" if info["left_goal_team"] == t else "right") for t in ("A", "B")}
    teams = {t: {"name": colour_name(info["centres"][t]), "rgb": [float(c) for c in histogram_rgb(info["centres"][t])],
                 "defends": defends[t]} for t in ("A", "B")}

    # outfield boxes with a team from their own shirt colour (goalkeepers and odd shirts left out)
    pos = boxes.filter(pl.col("box_team").is_not_null() & (pl.col("role") != "goalkeeper")).select(
        "frame", pl.col("box_team").alias("team"), "pitch_x", "pitch_y")
    ps = tm.per_second(tm.frame_metrics(pos, defends, length, fps), fps)

    truth = check = None
    if a.gt:
        truth = tm.per_second(tm.frame_metrics(truth_positions(a, tracks, boxes), defends, length, fps,
                                               min_players=1), fps)
        check = compare(ps, truth)

    a.out.mkdir(parents=True, exist_ok=True)
    ps.write_csv(a.out / "team_metrics.csv")
    if truth is not None:   # for checking the team report's notes (scripts/team_report.py --truth)
        truth.write_csv(a.out / "team_metrics_truth.csv")
    summary = {"name": a.name or a.run_dir.name, "fps": fps, "pitch_size": [length, width], "teams": teams,
               "averages": tm.summarise(ps), "metrics": {k: {"title": v[0], "unit": v[1], "about": v[2]}
                                                         for k, v in tm.METRICS.items()},
               "rules": {"min_players": tm.MIN_PLAYERS, "sample_s": tm.SAMPLE_S, "step_s": tm.STEP_S,
                         "smooth_s": tm.SMOOTH_S}}
    if truth is not None:
        # truth averaged over the same seconds as ours (seconds with < MIN_PLAYERS seen are skipped in ours)
        seen = ps.filter(pl.col("field_position_m").is_not_null()).select("t_s", "team")
        summary["truth_averages_same_seconds"] = tm.summarise(truth.join(seen, on=["t_s", "team"]))
        summary["check"] = check
    (a.out / "team_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    subtitle = f"{a.name or a.run_dir.name}  |  thin dots = each second, thick line = {tm.SMOOTH_S:.0f} s average"
    if truth is not None:
        subtitle += ", dashed = labelled truth (check)"
    for key in tm.METRICS:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        plot_metric(ax, key, ps, truth, teams)
        fig.suptitle(f"{tm.METRICS[key][0]}: {tm.METRICS[key][2]}", fontsize=11)
        fig.text(0.5, 0.01, subtitle, ha="center", fontsize=7.5, color="#555")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(a.out / f"{key.rsplit('_', 1)[0]}.png", dpi=DPI)
        plt.close(fig)
    overview(a.out / "overview.png", ps, truth, teams, subtitle)
    print(json.dumps({"out": str(a.out), "averages": summary["averages"], "check": check}, indent=2))


def truth_positions(a, tracks: pl.DataFrame, boxes: pl.DataFrame) -> pl.DataFrame:
    """Labelled players' foot points in metres, with their team: the team most of our boxes that
    overlap them got (no team for most of the time = goalkeeper, left out like ours)."""
    from soccer_analysis.evaluate import match_to_gt, read_mot

    if not a.calib:
        raise SystemExit("--gt needs --calib")
    gt = read_mot(a.gt).with_columns((pl.col("frame") - a.frame_base).alias("frame"))
    m = match_to_gt(tracks, read_mot(a.gt), frame_base=a.frame_base).filter(pl.col("gt_id") > 0)
    m = m.join(boxes.select("frame", "track_id", "box_team"), on=["frame", "track_id"])
    team = (m.group_by("gt_id").agg(pl.col("box_team").drop_nulls().mode().sort().first().alias("t"),
                                    pl.col("box_team").is_null().mean().alias("odd")))
    team = {int(g): (t if odd < 0.5 else None) for g, t, odd in zip(team["gt_id"], team["t"], team["odd"])}
    pm = load_pitch_map(a.calib)
    xy = pm.feet_to_pitch(gt.select(pl.col("x"), pl.col("y"), (pl.col("x") + pl.col("w")).alias("x2"),
                                    (pl.col("y") + pl.col("h")).alias("y2")).to_numpy())
    return (gt.with_columns(pl.Series("pitch_x", xy[:, 0]), pl.Series("pitch_y", xy[:, 1]),
                            pl.col("id").replace_strict(team, default=None, return_dtype=pl.String).alias("team"))
              .filter(pl.col("team").is_not_null()).select("frame", "team", "pitch_x", "pitch_y"))


def compare(ps: pl.DataFrame, truth: pl.DataFrame) -> dict:
    """Ours vs truth, per metric and team, on the 5 s averages (what the charts show) and per second."""
    out = {}
    for label, f in (("smoothed_5s", tm.smooth), ("per_second", lambda d: d)):
        j = f(ps).join(f(truth), on=["t_s", "team"], suffix="_true")
        res = {}
        for k in tm.METRICS:
            d = j.select((pl.col(k) - pl.col(f"{k}_true")).alias("d")).drop_nulls()["d"]
            if len(d):
                res[k] = {"median_abs": round(float(d.abs().median()), 2), "bias": round(float(d.mean()), 2),
                          "p90_abs": round(float(d.abs().quantile(0.9)), 2), "team_seconds": len(d)}
        out[label] = res
    out["seconds_measured_share"] = {t: round(float(ps.filter(pl.col("team") == t)["field_position_m"]
                                                    .is_not_null().mean()), 3) for t in ("A", "B")}
    return out


def _colour(teams: dict, t: str):
    return tuple(teams[t]["rgb"])


def plot_metric(ax, key: str, ps: pl.DataFrame, truth: pl.DataFrame | None, teams: dict, legend: bool = True) -> None:
    sm = tm.smooth(ps)
    outline = [pe.Stroke(linewidth=3.6, foreground="#222"), pe.Normal()]
    for t in ("A", "B"):
        c = _colour(teams, t)
        g, s = ps.filter(pl.col("team") == t), sm.filter(pl.col("team") == t)
        ax.scatter(g["t_s"] / 60, g[key], s=5, color=c, edgecolors="#222", linewidths=0.3, alpha=0.6, zorder=2)
        ax.plot(s["t_s"] / 60, s[key], color=c, lw=2.2, path_effects=outline, zorder=3,
                label=f"Team {t} ({teams[t]['name']} shirts, defends {teams[t]['defends']})")
        if truth is not None:
            tt = tm.smooth(truth).filter(pl.col("team") == t)
            ax.plot(tt["t_s"] / 60, tt[key], color=c, lw=1.3, ls=(0, (4, 2)), zorder=4,
                    path_effects=[pe.Stroke(linewidth=2.6, foreground="#222"), pe.Normal()])
    ax.set_ylabel(tm.METRICS[key][1])
    ax.set_xlabel("minutes into the clip")
    ax.set_facecolor("#e9eef0")
    ax.grid(alpha=0.5, color="white")
    ax.set_xlim(0, float(ps["t_s"].max()) / 60 + 1 / 60)
    if legend:
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.85)


def overview(out: Path, ps: pl.DataFrame, truth, teams: dict, subtitle: str) -> None:
    keys = list(tm.METRICS)
    fig, axes = plt.subplots(4, 2, figsize=(13, 12))
    for i, ax in enumerate(axes.flat):
        if i >= len(keys):
            ax.axis("off")
            continue
        plot_metric(ax, keys[i], ps, truth, teams, legend=(i == 0))
        ax.set_title(f"{tm.METRICS[keys[i]][0]} ({tm.METRICS[keys[i]][1]})", fontsize=10)
    last = axes.flat[len(keys)]
    notes = "\n".join(f"• {v[0]}: {v[2]}" for v in tm.METRICS.values())
    last.text(0, 1, "What the charts show\n\n" + notes + f"\n\nMeasured only when {tm.MIN_PLAYERS}+ of a team's 10 "
              "outfield\nplayers are on screen; goalkeepers left out. No player IDs used.",
              va="top", fontsize=8, wrap=True)
    fig.suptitle("Team metrics over time", fontsize=13)
    fig.text(0.5, 0.005, subtitle, ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.015, 1, 0.98))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
