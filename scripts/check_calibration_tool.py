"""Check the calibration tool (src/soccer_analysis/calibrate.py) against known calibrations.

1. **SoccerTrack v2 panoramas, hand clicks:** points picked by eye on a frame of 128057 (M7;
   configs/calib-check/128057-hand-clicks.json), fitted like the web app does, compared with the
   dataset's own calibration (configs/calib/soccertrack-v2/<seq>.json: 65 annotated keypoints +
   the camera's measured lens). The dataset's calibration is itself only good to ~0.1-3 m.
2. **SoccerTrack v2, simulated clicks:** the dataset's annotated keypoints that are tool
   landmarks / lie on tool lines, with random click errors (default 3 px), several clips.
3. **An ordinary wide-angle camera (simulated):** a pinhole camera with barrel distortion beside
   the halfway line (like a stadium camera); exact answer known.
Error = distance (m) between where the two calibrations put the same image point, on a grid
every 2.5 m over the pitch (parts visible in the frame).

    uv run python scripts/check_calibration_tool.py [--noise 3] [--seqs 128057,117093,132831]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from soccer_analysis import calibrate
from soccer_analysis.calibration import PitchMap, load_pitch_map
from soccer_analysis.landmarks import landmarks, lines

REPO = Path(__file__).resolve().parents[1]


def grid(length=105.0, width=68.0, step=2.5):
    gx, gy = np.meshgrid(np.arange(0, length + 0.01, step), np.arange(0, width + 0.01, step))
    return np.c_[gx.ravel(), gy.ravel()]


def compare(pm: PitchMap, truth_img: np.ndarray, truth_pitch: np.ndarray) -> str:
    e = np.linalg.norm(pm.to_pitch(truth_img) - truth_pitch, axis=1)
    return f"typical {np.median(e):.2f} m, 90% within {np.percentile(e, 90):.2f} m, worst {e.max():.2f} m"


def dataset_truth(seq: str):
    ref = load_pitch_map(REPO / f"configs/calib/soccertrack-v2/{seq}.json")
    w, h = ref.image_size
    img = ref.to_image(grid())
    ok = (img[:, 0] >= 0) & (img[:, 0] < w) & (img[:, 1] >= 0) & (img[:, 1] < h)
    return ref, img[ok], ref.to_pitch(img[ok])


def simulated_clicks(seq: str, noise: float, rng):
    d = json.loads((REPO / f"configs/calib/soccertrack-v2/{seq}.json").read_text())
    lm, by_line = landmarks(), {}
    for ln in lines():
        by_line[(ln["axis"], ln["value"])] = ln["id"]
    clicks, line_clicks = {}, []
    for ix, iy, px, py in d["points"]:
        ix, iy = ix + rng.normal(0, noise), iy + rng.normal(0, noise)
        hit = [m for m in lm if abs(m["x"] - px) < 0.3 and abs(m["y"] - py) < 0.3]
        if hit:
            clicks[hit[0]["id"]] = (ix, iy)
        elif ("y", py) in by_line:
            line_clicks.append({"line": by_line[("y", py)], "x": ix, "y": iy})
        elif ("x", px) in by_line:
            line_clicks.append({"line": by_line[("x", px)], "x": ix, "y": iy})
    return clicks, line_clicks, tuple(d["image_size"])


def ordinary_camera(noise: float, rng):
    """A 1920x1080 pinhole camera with barrel distortion (OpenCV's standard model, not the
    fisheye model the tool fits), 12 m up, 20 m behind the near touchline at the halfway line."""
    import cv2

    w, h = 1920, 1080
    K = np.array([[820.0, 0, w / 2], [0, 820.0, h / 2], [0, 0, 1]])
    dist = np.array([-0.28, 0.09, 0, 0, -0.012])
    C = np.array([52.5, 68 + 20, -12.0])                  # pitch z = 0, camera above (negative z = up)
    target = np.array([52.5, 30.0, 0.0])
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross([0, 0, -1.0], z); x /= np.linalg.norm(x)  # image x to the camera's right
    y = np.cross(z, x)
    R = np.stack([x, y, z]); rvec, tvec = cv2.Rodrigues(R)[0], -R @ C

    def project(XY):
        return cv2.projectPoints(np.c_[XY, np.zeros(len(XY))].reshape(-1, 1, 3), rvec, tvec, K, dist)[0].reshape(-1, 2)

    # The lens formula folds points far outside the view back into the picture: only keep points
    # inside the radius where the distortion still grows (a real camera can't see the others).
    r = np.linspace(0, 3, 3001)
    rd = r * (1 + dist[0] * r**2 + dist[1] * r**4 + dist[4] * r**6)
    r_ok = r[np.argmax(np.diff(rd) <= 0)] if (np.diff(rd) <= 0).any() else np.inf

    def visible(XY):
        cam = (R @ np.c_[XY, np.zeros(len(XY))].T).T + tvec.ravel()
        rn = np.hypot(cam[:, 0] / cam[:, 2], cam[:, 1] / cam[:, 2])
        return (cam[:, 2] > 0) & (rn < 0.95 * r_ok)

    def inside(p, XY):
        return (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h) & visible(XY)

    clicks = {}
    for m in landmarks():
        xy = np.array([[m["x"], m["y"]]])
        p = project(xy)
        if inside(p, xy)[0]:
            clicks[m["id"]] = tuple(p[0] + rng.normal(0, noise, 2))
    line_clicks = []
    for ln in lines():
        if ln["id"] in ("line_near_touchline", "line_far_touchline"):
            for a in np.linspace(ln["lo"] + 8, ln["hi"] - 8, 6):
                xy = np.array([[a, ln["value"]]]) if ln["axis"] == "y" else np.array([[ln["value"], a]])
                p = project(xy)
                if inside(p, xy)[0]:
                    line_clicks.append({"line": ln["id"], "x": p[0, 0] + rng.normal(0, noise), "y": p[0, 1] + rng.normal(0, noise)})
    g = grid()
    img = project(g)
    ok = inside(img, g)
    return clicks, line_clicks, (w, h), img[ok], g[ok]


def report(title: str, pm, rep, cmp: str, seconds: float) -> None:
    print(f"- {title}: {rep['points']} points + {rep['line_points']} on lines -> {rep['model']} "
          f"({seconds:.1f} s). Leave-one-out {rep['loo_median_m']} m typical. Vs known: {cmp}. "
          f"Warnings: {len(rep['warnings'])}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noise", type=float, default=3.0, help="simulated click error (px, standard deviation)")
    p.add_argument("--seqs", default="128057,117093,132831")
    a = p.parse_args()
    rng = np.random.default_rng(0)

    print("1. Hand clicks on SoccerTrack 128057 (M7) vs the dataset's calibration")
    hand = json.loads((REPO / "configs/calib-check/128057-hand-clicks.json").read_text())
    _, img, truth = dataset_truth("128057")
    for title, lc in (("landmarks only", []), ("landmarks + points on lines", hand["line_clicks"])):
        t = time.perf_counter()
        pm, rep = calibrate.fit(hand["clicks"], tuple(hand["image_size"]), line_clicks=lc)
        report(title, pm, rep, compare(pm, img, truth), time.perf_counter() - t)

    print(f"\n2. Simulated clicks (dataset keypoints + {a.noise:g} px random error) vs the dataset's calibration")
    for seq in a.seqs.split(","):
        clicks, lc, size = simulated_clicks(seq, a.noise, rng)
        _, img, truth = dataset_truth(seq)
        for title, use in (("landmarks only", []), ("+ points on lines", lc)):
            t = time.perf_counter()
            pm, rep = calibrate.fit(clicks, size, line_clicks=use)
            report(f"{seq} {title}", pm, rep, compare(pm, img, truth), time.perf_counter() - t)

    print(f"\n3. Ordinary wide-angle camera (simulated, exact answer known), {a.noise:g} px click error")
    clicks, lc, size, img, truth = ordinary_camera(a.noise, rng)
    for title, use in (("landmarks only", []), ("+ points on lines", lc)):
        t = time.perf_counter()
        pm, rep = calibrate.fit(clicks, size, line_clicks=use)
        report(title, pm, rep, compare(pm, img, truth), time.perf_counter() - t)


if __name__ == "__main__":
    main()
