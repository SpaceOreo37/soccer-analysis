"""First coach-facing outputs for one tracked clip: team heatmaps, average team shape and distance
covered per tracked player, as PNG images plus a table (tracks.csv) and a short README.md.

Needs a run folder with tracks.parquet that has pitch positions (tracked with a calibration) and
appearance.parquet (shirt colours). Runs on the Mac in seconds (no GPU, no video).

    uv run python scripts/coach_report.py \
        --run-dir outputs/eval/soccertrack-v2/rfdetr-medium-st2-tiling-auto-pitchm-ocsort-stitch-colour-gated-thr0.7/128057 \
        --name "M7 (SoccerTrack v2 128057)" --out outputs/coach/128057 \
        --gt outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto/gt/128057.txt --frame-base 0 \
        --calib configs/calib/soccertrack-v2/128057.json

--gt (optional, labelled clips only) adds a check against the ground truth: how often each track
really is one player, whether the team split is right, and how close the distances are.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from soccer_analysis import coach, coach_plots
from soccer_analysis.calibration import load_pitch_map
from soccer_analysis.tables import read_json
from soccer_analysis.teams import assign_teams, box_teams, colour_name, histogram_rgb


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", default="", help="clip name for the captions")
    p.add_argument("--gt", type=Path, help="MOT ground truth for a check (labelled clips only)")
    p.add_argument("--frame-base", type=int, default=1, help="first frame number in --gt (SoccerTrack v2: 0)")
    p.add_argument("--calib", type=Path, help="pitch calibration, to map --gt boxes to metres for the distance check")
    a = p.parse_args()

    tracks = pl.read_parquet(a.run_dir / "tracks.parquet")
    if "pitch_x" not in tracks.columns:
        raise SystemExit("tracks.parquet has no pitch positions: track with a calibration (--calib / --calib-dir)")
    appearance = pl.read_parquet(a.run_dir / "appearance.parquet")
    video = read_json(a.run_dir / "detect.json")["video"]
    fps, n_frames = float(video["fps"]), int(video["frames_processed"])

    calib_info = read_json(a.run_dir / "track.json").get("calibration") or {}
    pitch_size = tuple(calib_info.get("pitch_size") or (105.0, 68.0))
    coach_plots.set_pitch_size(*pitch_size)
    table, info = assign_teams(tracks, appearance, pitch_length=pitch_size[0])
    boxes = box_teams(tracks, appearance, table, info)
    summary = coach.flag_tracks(coach.track_summary(boxes, fps, n_frames))
    teams = {t: {"name": colour_name(info["centres"][t]), "rgb": histogram_rgb(info["centres"][t]),
                 "defends": "left" if info["left_goal_team"] == t else "right"} for t in ("A", "B")}

    a.out.mkdir(parents=True, exist_ok=True)
    minutes = n_frames / fps / 60
    # tracks shorter than this are left out of the distance chart/table: 30 s, or half of a short clip
    min_seconds = min(30.0, 0.5 * n_frames / fps)
    subtitle = f"{a.name or a.run_dir.name}, {int(minutes)}:{round(minutes % 1 * 60):02d} of play"
    grids = {}
    for t in ("A", "B"):
        grids[t], extent = coach.team_heatmap(boxes, t, length=pitch_size[0], width=pitch_size[1])
    coach_plots.plot_heatmaps(grids, extent, teams, a.out / "heatmaps.png", subtitle)
    coach_plots.plot_shape(summary, teams, a.out / "shape.png", subtitle)
    coach_plots.plot_distances(summary, teams, a.out / "distance.png", subtitle, min_seconds=min_seconds)

    check = None
    if a.gt:
        summary, check = ground_truth_check(tracks, appearance, boxes, summary, a.gt, a.frame_base, fps, info, a.calib)
    summary.write_csv(a.out / "tracks.csv")
    write_readme(a.out, a, summary, teams, check, fps, n_frames, min_seconds)
    shown = summary.filter(pl.col("team").is_not_null() & (pl.col("seconds") >= min_seconds))
    (a.out / "summary.json").write_text(json.dumps({   # for the web app's results page
        "name": a.name or a.run_dir.name, "minutes": round(minutes, 2), "fps": fps, "frames": n_frames,
        "teams": {t: {**v, "rgb": [round(float(c), 3) for c in v["rgb"]]} for t, v in teams.items()},
        "tracks": len(summary), "min_seconds": min_seconds, "tracks_shown": len(shown), "reliable_shown": int(shown["reliable"].sum()),
        "rules": {"min_coverage": coach.MIN_COVERAGE, "min_team_share": coach.MIN_TEAM_SHARE,
                  "max_close": coach.MAX_CLOSE, "close_m": coach.CLOSE_M, "smooth_s": coach.SMOOTH_S},
        "check": check}, indent=2) + "\n")
    print(json.dumps({"out": str(a.out), "teams": {t: v["name"] for t, v in teams.items()},
                      "tracks": len(summary), "reliable": int(summary["reliable"].sum()), "check": check}, indent=2))


def ground_truth_check(tracks, appearance, boxes, summary, gt_path, frame_base, fps, info, calib):
    """Compare with labels: track purity, team split, distance error. For our own evaluation only."""
    from soccer_analysis.appearance import bhattacharyya
    from soccer_analysis.evaluate import match_to_gt, read_mot
    from soccer_analysis.stitch import _colour_columns, attach_colour

    gt = read_mot(gt_path)
    m = match_to_gt(tracks, gt, frame_base=frame_base)
    pur = (m.filter(pl.col("gt_id") > 0).group_by("track_id")
             .agg(pl.col("gt_id").mode().sort().first().alias("gt_player"),
                  (pl.col("gt_id") == pl.col("gt_id").mode().sort().first()).mean().round(3).alias("purity")))
    summary = summary.join(pur, on="track_id", how="left")

    # labelled players' teams: their average shirt colour (over our matched boxes) -> nearest team colour
    mb = m.join(boxes.select("frame", "track_id", "box_team"), on=["frame", "track_id"])
    col = attach_colour(m, appearance)
    cols = _colour_columns(col)
    gcol = col.filter(pl.col("gt_id") > 0, pl.col("c00").is_not_null()).group_by("gt_id").agg([pl.col(c).mean() for c in cols])
    centres = np.stack([info["centres"]["A"], info["centres"]["B"]])
    d = bhattacharyya(gcol.select(cols).to_numpy()[:, None], centres[None])
    gteam = {int(g): ("A" if k == 0 else "B") for g, k in zip(gcol["gt_id"], d.argmin(1))}
    gk = {int(g): bool(v) for g, v in zip(gcol["gt_id"], d.min(1) > 0.5)}
    lab = mb.filter(pl.col("gt_id") > 0).with_columns(
        pl.col("gt_id").replace_strict(gteam, default=None, return_dtype=pl.String).alias("gt_team"),
        pl.col("gt_id").replace_strict(gk, default=False, return_dtype=pl.Boolean).alias("gt_gk"))
    outfield = lab.filter(~pl.col("gt_gk"))
    team_right = float((outfield["box_team"] == outfield["gt_team"]).mean())

    # distance: each labelled player's own distance, same method, vs our long reliable tracks of them
    gtd = gt.with_columns((pl.col("frame") - frame_base).alias("frame"))
    pm = load_pitch_map(calib) if calib else None
    if pm is not None:
        xy = pm.feet_to_pitch(gtd.select(pl.col("x"), pl.col("y"), (pl.col("x") + pl.col("w")).alias("x2"),
                                         (pl.col("y") + pl.col("h")).alias("y2")).to_numpy())
    rel = summary.filter(pl.col("reliable") & (pl.col("role") == "player"))
    unrel = summary.filter(~pl.col("reliable") & (pl.col("role") == "player") & (pl.col("coverage") >= 0.5))
    check = {
        "outfield_boxes_right_team": round(team_right, 3),
        "reliable_tracks": len(rel), "reliable_purity_median": _med(rel["purity"]),
        "reliable_purity_min": _min(rel["purity"]),
        "reliable_share_purity_ge_0.9": _share(rel["purity"], 0.9),
        "flagged_long_tracks": len(unrel), "flagged_purity_median": _med(unrel["purity"]),
        "flagged_share_purity_ge_0.9": _share(unrel["purity"], 0.9),
    }
    if pm is not None:
        g = gtd.with_columns(pl.Series("pitch_x", xy[:, 0]), pl.Series("pitch_y", xy[:, 1]),
                             pl.col("id").alias("track_id"), pl.lit("X").alias("box_team"),
                             pl.lit("X").alias("team"), pl.lit("player").alias("role"))
        truth = coach.track_summary(g, fps, int(g["frame"].max()) + 1).select(
            pl.col("track_id").alias("gt_player"), pl.col("distance_m").alias("gt_player_distance_m"))
        summary = summary.join(truth, on="gt_player", how="left")
        full = summary.filter(pl.col("reliable") & (pl.col("role") == "player") & (pl.col("coverage") >= 0.95))
        if len(full):
            err = (full["distance_m"] / full["gt_player_distance_m"] - 1) * 100
            check["full_reliable_tracks"] = len(full)
            check["distance_error_pct_median"] = round(float(err.median()), 1)
            check["distance_error_pct_max_abs"] = round(float(err.abs().max()), 1)
    return summary, check


def _med(s):
    s = s.drop_nulls()
    return round(float(s.median()), 3) if len(s) else None


def _min(s):
    s = s.drop_nulls()
    return round(float(s.min()), 3) if len(s) else None


def _share(s, v):
    s = s.drop_nulls()
    return round(float((s >= v).mean()), 3) if len(s) else None


def write_readme(out: Path, a, summary, teams, check, fps, n_frames, min_seconds: float = 30.0) -> None:
    rel = summary.filter(pl.col("reliable") & pl.col("team").is_not_null() & (pl.col("seconds") >= min_seconds))
    shown = summary.filter(pl.col("team").is_not_null() & (pl.col("seconds") >= min_seconds))
    lines = [f"# Coach outputs: {a.name or a.run_dir.name}", "",
             f"Made by `scripts/coach_report.py` from `{a.run_dir}`.", "",
             "- `heatmaps.png`: where each team's outfield players spent their time.",
             "- `shape.png`: each tracked player's average position (the team's average shape).",
             "- `distance.png`: distance covered per tracked player; hatched bars are not trustworthy.",
             "- `tracks.csv`: the numbers behind the pictures, one row per track.", "",
             "## Teams", ""]
    for t, v in teams.items():
        lines.append(f"- Team {t}: {v['name']} shirts, defends the {v['defends']} goal (as seen from the camera).")
    lines += ["", "## Which numbers to trust", "",
              f"{len(rel)} of {len(shown)} tracks on screen for {min_seconds:.0f} s or more pass all checks. A track is flagged when:",
              f"- it was on screen for less than {coach.MIN_COVERAGE:.0%} of the clip (the player is split over several IDs),",
              f"- its shirt colour says the other team for more than {1 - coach.MIN_TEAM_SHARE:.0%} of the time "
              "(the ID jumped to an opponent),",
              f"- it had more than {coach.MAX_CLOSE} close calls (< {coach.CLOSE_M} m) with teammates: same-shirt swaps "
              "are invisible to the colour check, so many close calls mean a swap is likely.",
              "", "Team heatmaps are the most robust output: they don't need IDs, only each box's shirt colour. "
              "Average positions and distances are per track, so ID swaps mix two players' numbers.",
              f"Distances use positions smoothed over {coach.SMOOTH_S:g} s; the method itself is about ±10% "
              "(see docs/eval-results.md)."]
    if check:
        lines += ["", "## Check against the labels (evaluation clip only)", "", "```", json.dumps(check, indent=2), "```"]
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
