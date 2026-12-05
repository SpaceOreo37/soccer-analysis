"""Score the ball track against SoccerTrack v2's reference ball (ball/<match>_<half>_ball.npz).

The reference is a reconstruction, not a per-frame measurement: it is anchored at annotated
ball events (passes, shots, ...) and moves in straight constant-speed lines between them, and in
matches 132831 (M9) and 132877 (M10) it is clamped to the pitch rectangle. So scores use a
tolerance in metres and are best read as comparisons between methods, not as absolute truth.
Clip start offsets: configs/ball-reference/soccertrack-v2.json (scripts/align_ball_reference.py).

Per frame with a reference ball:
- found@3m: we output a ball within 3 m of it (share of reference frames; also @5m);
- right@3m: share of our ball frames that are within 3 m (when we show a ball, is it the ball?);
- F1@3m: balance of the two (used to choose settings on the validation clips).

    uv run python scripts/evaluate_ball.py --sequences 117093,132877 --tag val \
        --grid '{"min_conf": [0.1, 0.2, 0.3], "static_frac": [0.2, 0.3, 0.5]}'
    uv run python scripts/evaluate_ball.py --sequences 128057,132831 --tag test --params '{"min_conf": 0.2}'
Results: outputs/eval/soccertrack-v2/ball/<name>/results-<tag>.json and .md.
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from soccer_analysis.ball import BallParams, best_ball_per_frame, track_ball
from soccer_analysis.calibration import load_pitch_map
from soccer_analysis.tables import read_json

REPO = Path(__file__).resolve().parents[1]
TOL = (3.0, 5.0)


def reference(ball_dir: Path, offsets: dict, seq: str, n: int) -> np.ndarray:
    from align_ball_reference import load_reference  # same folder

    o = offsets["clips"][seq]
    ref = load_reference(ball_dir / f"{seq}_{o['half']}_ball.npz")
    out = np.full((n, 2), np.nan)
    rows = np.arange(n) + int(o["start_frame"])
    ok = (rows >= 0) & (rows < len(ref))
    out[ok] = ref[rows[ok]]
    return out


def score(pred: pl.DataFrame, ref: np.ndarray) -> dict:
    """pred: frame, pitch_x, pitch_y (one row per frame with a ball)."""
    has_ref = ~np.isnan(ref[:, 0])
    pred = pred.filter(pl.col("frame") < len(ref))
    f = pred["frame"].to_numpy().astype(int)
    err = np.linalg.norm(pred.select("pitch_x", "pitch_y").to_numpy() - ref[f], axis=1)
    on_ref = has_ref[f]
    out = {"frames_with_reference": int(has_ref.sum()), "frames_with_ball": int(len(f))}
    for t in TOL:
        hit = on_ref & (err <= t)
        out[f"found@{t:g}m"] = int(hit.sum())
        out[f"right@{t:g}m"] = int(hit.sum())  # same hits; divided differently below
    out["shown_on_reference_frames"] = int(on_ref.sum())
    out["median_error_m_when_within_5m"] = round(float(np.median(err[on_ref & (err <= 5)])), 2) if (on_ref & (err <= 5)).any() else None
    return out


def rates(c: dict) -> dict:
    r = {}
    for t in TOL:
        found = c[f"found@{t:g}m"] / max(c["frames_with_reference"], 1)
        right = c[f"right@{t:g}m"] / max(c["shown_on_reference_frames"], 1)
        r[f"found@{t:g}m"] = round(100 * found, 1)
        r[f"right@{t:g}m"] = round(100 * right, 1)
        r[f"F1@{t:g}m"] = round(100 * (2 * found * right / (found + right) if found + right else 0.0), 1)
    r["shown"] = round(100 * c["shown_on_reference_frames"] / max(c["frames_with_reference"], 1), 1)
    return r


def combine(per_seq: dict) -> dict:
    keys = [k for k in next(iter(per_seq.values())) if isinstance(next(iter(per_seq.values()))[k], int)]
    return {k: sum(v[k] for v in per_seq.values()) for k in keys}


def run(method: str, params: BallParams, seqs: list[str], args, offsets: dict, cache: dict) -> dict:
    per = {}
    for seq in seqs:
        if seq not in cache:
            run_dir = args.det_dir / seq
            det = pl.read_parquet(run_dir / "detections.parquet")
            video = read_json(run_dir / "detect.json")["video"]
            pm = load_pitch_map(args.calib_dir / f"{seq}.json")
            cache[seq] = (det, float(video["fps"]), int(video["frames_processed"]), pm,
                          reference(args.ball_dir, offsets, seq, int(video["frames_processed"])))
        det, fps, n, pm, ref = cache[seq]
        if method == "best-per-frame":
            b = best_ball_per_frame(det, params.min_conf)
            xy = pm.feet_to_pitch(b.select("x1", "y1", "x2", "y2").to_numpy())
            pred = b.select("frame").with_columns(pl.Series("pitch_x", xy[:, 0]), pl.Series("pitch_y", xy[:, 1]))
        else:
            pred = track_ball(det, pm, fps, params)
        per[seq] = score(pred, ref)
    return {"per_sequence": {s: {**c, **rates(c)} for s, c in per.items()},
            "combined": {**combine(per), **rates(combine(per))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--det-dir", type=Path, default=REPO / "outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto",
                    help="folder with <seq>/detections.parquet (pretrained RF-DETR: it has the ball class)")
    ap.add_argument("--ball-dir", type=Path, default=REPO / "data/soccertrack-v2/ball")
    ap.add_argument("--offsets", type=Path, default=REPO / "configs/ball-reference/soccertrack-v2.json")
    ap.add_argument("--calib-dir", type=Path, default=REPO / "configs/calib/soccertrack-v2")
    ap.add_argument("--params", default="{}", help="JSON overrides of BallParams")
    ap.add_argument("--grid", help="JSON {param: [values]}: try every combination, keep the best F1@3m")
    ap.add_argument("--name", default="ball-track")
    a = ap.parse_args()
    seqs = a.sequences.split(",")
    offsets = json.loads(a.offsets.read_text())
    cache: dict = {}
    base = BallParams(**json.loads(a.params))
    rows = []
    out = {"created": datetime.now().isoformat(timespec="seconds"), "tag": a.tag, "sequences": seqs,
           "detections": str(a.det_dir), "reference": "SoccerTrack v2 v1.2 ball/ (reconstructed, see docstring)"}
    old = run("best-per-frame", BallParams(min_conf=0.3), seqs, a, offsets, cache)
    out["baseline_best_per_frame_0.3"] = old
    print(f"baseline (most confident >= 0.3 per frame): {old['combined']}")
    if a.grid:
        grid = json.loads(a.grid)
        keys = list(grid)
        for values in itertools.product(*grid.values()):
            p = BallParams(**{**base.to_dict(), **dict(zip(keys, values))})
            r = run("track", p, seqs, a, offsets, cache)
            rows.append({**dict(zip(keys, values)), **{k: r["combined"][k] for k in ("found@3m", "right@3m", "F1@3m", "found@5m", "shown")}})
            print(rows[-1])
        best = max(rows, key=lambda r: r["F1@3m"])
        base = BallParams(**{**base.to_dict(), **{k: best[k] for k in keys}})
        out["grid"] = rows
        print("best:", best)
    res = run("track", base, seqs, a, offsets, cache)
    out["params"] = base.to_dict()
    out["result"] = res
    d = REPO / "outputs/eval/soccertrack-v2/ball" / a.name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"results-{a.tag}.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = [f"# Ball track vs SoccerTrack reference ({a.tag})", "", f"params: `{json.dumps(base.to_dict())}`", "",
             "| clip | method | shown % | found@3m % | right@3m % | F1@3m | found@5m % |", "|---|---|---|---|---|---|---|"]
    for label, r in (("most confident >= 0.3", old), ("ball track", res)):
        for s, v in [*r["per_sequence"].items(), ("COMBINED", r["combined"])]:
            lines.append(f"| {s} | {label} | {v['shown']} | {v['found@3m']} | {v['right@3m']} | {v['F1@3m']} | {v['found@5m']} |")
    (d / f"results-{a.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
