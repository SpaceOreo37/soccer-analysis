"""Build pitch outlines (configs/pitch/<dataset>/<seq>.json) and pitch calibrations
(configs/calib/<dataset>/<seq>.json, see src/soccer_analysis/calibration.py) from SoccerTrack v2's
pitch keypoints and lens intrinsics.

SoccerTrack v2's `raw/<seq>/<seq>_keypoints.json` maps pitch positions in metres to pixels in
the clip, e.g. "(0,68)": [105.0, 599.0]. The pitch is 105 x 68 m; y = 68 is the near touchline,
y = 0 the far one, x = 0 / 105 the goal lines. 54 of the 65 points lie on the outer lines (every
5.5 m along the touchlines), which is enough to trace the curved (lens-distorted) outline
directly, with no homography or distortion model needed.

The outline walks the boundary: near touchline (x 0 -> 105), right goal line (y 68 -> 0),
far touchline (x 105 -> 0), left goal line (y 0 -> 68).

The calibration uses all 65 keypoints (outer lines + penalty areas + halfway line) and the
fisheye lens model in `<seq>_camera_intrinsics.npz` (K, D, Knew).

Download only the small calibration files (not the 44 MB mapx/mapy distortion maps):
    hf download atomscott/soccertrack-v2 --repo-type dataset --local-dir data/soccertrack-v2 \\
        --include "raw/*/*_keypoints.json" "raw/*/*_camera_intrinsics.npz"

Then:
    uv run python scripts/pitch_from_keypoints.py --raw-dir data/soccertrack-v2/raw \\
        --sizes-from outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto

The image size is read from clips/<seq>.mp4 under --clips-dir if present, otherwise from a
cached run's <seq>/detect.json under --sizes-from.
"""

from __future__ import annotations

import argparse
import ast
import json
from datetime import date
from pathlib import Path

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0


def load_keypoints(path: Path) -> dict[tuple[float, float], tuple[float, float]]:
    return {tuple(float(v) for v in ast.literal_eval(k)): (float(x), float(y))
            for k, (x, y) in json.loads(path.read_text()).items()}


def outline_from_keypoints(kp: dict[tuple[float, float], tuple[float, float]]) -> list[list[float]]:
    """Image-space polygon along the outer lines, in boundary order (no repeated corners)."""
    L, W = PITCH_LENGTH, PITCH_WIDTH
    near = sorted((k for k in kp if k[1] == W), key=lambda k: k[0])                    # x 0 -> 105
    right = sorted((k for k in kp if k[0] == L and 0 < k[1] < W), key=lambda k: -k[1])  # y 68 -> 0
    far = sorted((k for k in kp if k[1] == 0), key=lambda k: -k[0])                     # x 105 -> 0
    left = sorted((k for k in kp if k[0] == 0 and 0 < k[1] < W), key=lambda k: k[1])    # y 0 -> 68
    for corner in ((0, W), (L, W), (L, 0), (0, 0)):
        if corner not in kp:
            raise ValueError(f"missing pitch corner {corner}")
    return [list(kp[k]) for k in near + right + far + left]


def image_size(seq: str, clips_dir: Path | None, sizes_from: Path | None) -> tuple[int, int]:
    if clips_dir and (clips_dir / f"{seq}.mp4").exists():
        import cv2
        cap = cv2.VideoCapture(str(clips_dir / f"{seq}.mp4"))
        size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return size
    if sizes_from and (sizes_from / seq / "detect.json").exists():
        v = json.loads((sizes_from / seq / "detect.json").read_text())["video"]
        return int(v["width"]), int(v["height"])
    raise SystemExit(f"{seq}: can't find the image size (give --clips-dir or --sizes-from)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, required=True, help="SoccerTrack v2 raw/ folder")
    parser.add_argument("--out-dir", type=Path, default=Path("configs/pitch/soccertrack-v2"))
    parser.add_argument("--calib-dir", type=Path, default=Path("configs/calib/soccertrack-v2"))
    parser.add_argument("--clips-dir", type=Path, help="folder with <seq>.mp4 (for the image size)")
    parser.add_argument("--sizes-from", type=Path, help="run folder with <seq>/detect.json (for the image size)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for kp_file in sorted(args.raw_dir.glob("*/*_keypoints.json")):
        seq = kp_file.parent.name
        width, height = image_size(seq, args.clips_dir, args.sizes_from)
        polygon = outline_from_keypoints(load_keypoints(kp_file))
        outside = [p for p in polygon if not (-50 <= p[0] <= width + 50 and -50 <= p[1] <= height + 50)]
        if outside:
            raise SystemExit(f"{seq}: {len(outside)} outline points lie outside the {width}x{height} frame")
        out = args.out_dir / f"{seq}.json"
        out.write_text(json.dumps({
            "camera": f"SoccerTrack v2 {seq}",
            "image_size": [width, height],
            "polygon": polygon,
            "source": f"SoccerTrack v2 raw/{seq}/{kp_file.name}: annotated pitch keypoints on the outer "
                      f"lines (CC BY 4.0, see docs/attributions.md)",
            "created": date.today().isoformat(),
        }, indent=1) + "\n")
        print(f"{seq}: {len(polygon)} points, {width}x{height} -> {out}")
        write_calibration(seq, kp_file, (width, height), args.calib_dir)


def write_calibration(seq: str, kp_file: Path, size: tuple[int, int], out_dir: Path) -> None:
    import numpy as np

    from soccer_analysis.calibration import load_pitch_map

    kp = load_keypoints(kp_file)
    intr = kp_file.parent / f"{seq}_camera_intrinsics.npz"
    lens = None
    if intr.exists():
        z = np.load(intr, allow_pickle=True)
        lens = {"model": "fisheye", "K": z["K"].tolist(), "D": z["D"].ravel().tolist(), "P": z["Knew"].tolist()}
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{seq}.json"
    out.write_text(json.dumps({
        "camera": f"SoccerTrack v2 {seq}",
        "image_size": list(size),
        "pitch_size": [PITCH_LENGTH, PITCH_WIDTH],
        "lens": lens,
        "points": [[ix, iy, px, py] for (px, py), (ix, iy) in kp.items()],
        "source": f"SoccerTrack v2 raw/{seq}/{kp_file.name} (annotated pitch keypoints) and "
                  f"{intr.name} (fisheye lens model K, D, Knew) (CC BY 4.0, see docs/attributions.md)",
        "created": date.today().isoformat(),
    }, indent=1) + "\n")
    pmap = load_pitch_map(out)
    print(f"{seq}: calibration with {pmap.n_points} points, homography-only error "
          f"{pmap.homography_error_m} m (spline corrects it) -> {out}")


if __name__ == "__main__":
    main()
