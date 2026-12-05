"""Find where each SoccerTrack v2 4-minute MOT clip starts inside its half, using the dataset's
ball track (ball/<match>_<half>_ball.npz) and the clip's labelled players: at the right offset,
the reference ball is usually at some player's feet (it's anchored at passes, shots, ...).
Uses only labels, never our detector, so the ball score isn't flattered by the alignment.

    uv run python scripts/align_ball_reference.py --sequences 117093,132877,128057,132831 \
        --out configs/ball-reference/soccertrack-v2.json

Cost of an offset = median distance (m, capped at 15) from the reference ball to the nearest
labelled player over the clip. Searched: both halves, offsets from -6000 frames (clip starting
before the half video) to the end, every 5 frames, then every frame around the best.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from soccer_analysis.calibration import load_pitch_map
from soccer_analysis.evaluate import read_mot

PAD = 6000


def players_in_metres(gt_path: Path, calib: Path) -> np.ndarray:
    gt = read_mot(gt_path)
    xy = load_pitch_map(calib).feet_to_pitch(
        gt.select("x", "y", (pl.col("x") + pl.col("w")).alias("x2"), (pl.col("y") + pl.col("h")).alias("y2")).to_numpy())
    ids = sorted(gt["id"].unique().to_list())
    col = {i: k for k, i in enumerate(ids)}
    P = np.full((int(gt["frame"].max()) + 1, len(ids), 2), np.nan)
    P[gt["frame"].to_numpy(), [col[i] for i in gt["id"].to_list()]] = xy
    return P


def load_reference(path: Path) -> np.ndarray:
    """(N, 2) ball positions in our pitch frame (x 0..105 from the left goal line, y 0..68 from the
    far touchline). The dataset's origin is the centre spot with y towards the near touchline."""
    z = np.load(path)
    if bool(z["y_flipped"]):
        raise ValueError(f"{path}: y_flipped is set; handle the flip before using it")
    return np.stack([z["x"] + 52.5, z["y"] + 34.0], 1).astype(np.float64)


def cost(B: np.ndarray, P: np.ndarray, k: int, frames: np.ndarray) -> float:
    b = B[k + PAD + frames]
    ok = ~np.isnan(b[:, 0])
    if ok.sum() < 300:
        return np.inf
    d = np.nanmin(np.linalg.norm(P[frames][ok] - b[ok][:, None], axis=2), 1)
    return float(np.median(np.minimum(d, 15.0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", required=True)
    ap.add_argument("--gt-dir", type=Path, default=Path("outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto/gt"))
    ap.add_argument("--ball-dir", type=Path, default=Path("data/soccertrack-v2/ball"))
    ap.add_argument("--calib-dir", type=Path, default=Path("configs/calib/soccertrack-v2"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    result = {"how": "scripts/align_ball_reference.py: clip frame f (0-based) = ball row f + start_frame "
                     "(0-based row of the half's ball array); found by matching the reference ball to the "
                     "clip's labelled players",
              "dataset_revision": "v1.2", "clips": {}}
    for seq in a.sequences.split(","):
        P = players_in_metres(a.gt_dir / f"{seq}.txt", a.calib_dir / f"{seq}.json")
        n = len(P)
        best = None
        for half in ("1st", "2nd"):
            ref = load_reference(a.ball_dir / f"{seq}_{half}_ball.npz")
            B = np.concatenate([np.full((PAD, 2), np.nan), ref, np.full((n, 2), np.nan)])
            ks = np.arange(-PAD + 300, len(ref) - 300, 5)
            coarse = np.array([cost(B, P, k, np.arange(0, n, 10)) for k in ks])
            k0 = int(ks[np.argmin(coarse)])
            fine = np.arange(k0 - 10, k0 + 11)
            cf = np.array([cost(B, P, k, np.arange(n)) for k in fine])
            k = int(fine[np.argmin(cf)])
            elsewhere = float(np.min(coarse[np.abs(ks - k) > 250]))
            print(f"{seq} {half}: start {k:+d} ({k / 25 / 60:.2f} min), cost {cf.min():.2f} m, best elsewhere {elsewhere:.2f} m")
            if best is None or cf.min() < best["cost_m"]:
                best = {"half": half, "start_frame": k, "cost_m": round(float(cf.min()), 2),
                        "best_elsewhere_m": round(elsewhere, 2)}
        result["clips"][seq] = best
        print("=>", seq, best)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
