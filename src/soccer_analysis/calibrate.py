"""Make a pitch calibration from clicked landmarks (fixed cameras), as the web app's tool does.

The user clicks known pitch points (landmarks.py: corners, penalty-area corners, centre spot...)
in one frame of the video. Each is a matched pair (image pixel <-> pitch metres). They can also
click any point along a straight pitch line (touchline, goal line, halfway line, penalty-area
lines) where only one coordinate is known (e.g. y = 68 m on the near touchline): useful where
there are no landmarks, e.g. along the near touchline of a wide-angle camera.

Mappings tried (all end in the format calibration.py loads, so the pipeline needs no changes):
- **homography**: a flat pitch through an ideal lens; 4+ landmarks. Right for ordinary cameras
  with little lens bending.
- **lens** / **wide-angle lens**: a camera model fitted to the clicks (position, angle, focal
  length, centre and 2-3 lens-bending numbers; OpenCV's usual model for ordinary lenses, and its
  fisheye model, which suits the stitched SoccerTrack panoramas), so curved lines come out
  straight. Needs 8+ landmarks. On a SoccerTrack panorama, clicks alone with a plain homography were up to ~16 m
  wrong in places without landmarks; with the lens model ~3.6 m at worst (devlog 2026-12-07).
- each **+ spline**: a smooth correction that passes exactly through every click (also follows
  click mistakes).
Choice: the **leave-one-out error**: leave one landmark out, fit with the others, see how far
(metres) the fit puts it from where it really is, for every landmark in turn (lens fixed, as
fitted with all). The lens model is preferred when it worked (score < 2x the plain one's): line
points let the plain mappings bend through them and look better in this check than they are. That's also the accuracy estimate shown to the user, and one
large value usually means a wrong click or the wrong landmark picked. Our own code (Apache-2.0).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from soccer_analysis.calibration import PitchMap
from soccer_analysis.landmarks import landmarks, lines, pitch_lines

MIN_POINTS = 4            # a homography needs 4 landmarks
MIN_POINTS_CHECKED = 6    # below this the leave-one-out check means little
MIN_LENS_POINTS = 8       # the lens model has 12 numbers to fit
BAD_CLICK_M = 4.0         # a click this far (m) from where the others put it, and 3x the typical, is flagged
LINE_MARGIN_M = 1.0       # a line click may sit this far past the end of its line


# ------------------------------------------------------------------------------- lens model
def _K(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


LENS_MODELS = ("fisheye", "standard")


def _project(p: np.ndarray, XY: np.ndarray, model: str = "fisheye") -> np.ndarray:
    """Camera numbers p = [rvec(3), tvec(3), f, aspect, cx, cy, k1, k2, (k3)] -> image pixels of
    pitch points. fy = f * aspect: stitched panoramas are squashed vertically, ordinary cameras ~1.
    "fisheye": OpenCV's fisheye model (angle-based; the SoccerTrack panoramas). "standard": OpenCV's
    usual model for ordinary lenses (radial k1, k2, k3)."""
    import cv2

    obj = np.c_[XY, np.zeros(len(XY))].reshape(-1, 1, 3)
    K = _K(p[6], p[6] * p[7], p[8], p[9])
    if model == "fisheye":
        D = np.array([p[10], p[11], 0.0, 0.0]).reshape(4, 1)
        return cv2.fisheye.projectPoints(obj, p[:3].reshape(3, 1), p[3:6].reshape(3, 1), K, D)[0].reshape(-1, 2)
    return cv2.projectPoints(obj, p[:3], p[3:6], K, _std_D(p))[0].reshape(-1, 2)


def _std_D(p):
    return np.array([p[10], p[11], 0.0, 0.0, p[12]])


def _pose_from_homography(K, D, img, pitch, model):
    """Starting camera pose for given lens numbers: straighten the clicks, then split the
    homography into rotation + translation (the textbook planar pose)."""
    import cv2

    if model == "fisheye":
        und = cv2.fisheye.undistortPoints(img[None].astype(np.float64), K, D.reshape(4, 1))[0]
    else:
        und = cv2.undistortPoints(img[None].astype(np.float64), K, D).reshape(-1, 2)
    H, _ = cv2.findHomography(pitch, und, 0)
    if H is None:
        return None
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    lam = 1 / np.linalg.norm(h1)
    for s in (lam, -lam):
        R = np.c_[s * h1, s * h2, np.cross(s * h1, s * h2)]
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            continue
        t = s * h3
        z = (R @ np.c_[pitch, np.zeros(len(pitch))].T + t[:, None])[2]
        if (z > 0).mean() > 0.5:   # the pitch must be in front of the camera
            return cv2.Rodrigues(R)[0].ravel(), t
    return None


def _line_xy(line: dict, along) -> np.ndarray:
    along = np.asarray(along, dtype=np.float64)
    v = np.full_like(along, line["value"])
    return np.c_[v, along] if line["axis"] == "x" else np.c_[along, v]


def fit_lens(fixed: np.ndarray, line_pts: list[tuple[float, float, dict]], image_size: tuple[int, int],
             model: str = "fisheye"):
    """Fit a camera model to landmarks (N, 4: image x, y, pitch x, y) and line clicks
    [(image x, image y, line)]. Returns (lens dict, pitch points of the line clicks, rms px) or None."""
    import cv2
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    w, h = image_size
    img, pitch = fixed[:, :2], fixed[:, 2:]
    nk = 2 if model == "fisheye" else 3
    n_cam = 10 + nk
    lb = np.r_[[-np.inf] * 6, 0.1 * w, 0.25, 0, 0, [-1.0] * nk]
    ub = np.r_[[np.inf] * 6, 5 * w, 4.0, w, h, [1.0] * nk]

    def proj(p, XY):
        return _project(p, XY, model)

    def resid_fixed(p):
        return (proj(p, pitch) - img).ravel()

    # 1) landmarks only, from several starting guesses (focal length, pixel shape, lens bending)
    if model == "fisheye":
        starts = [(f, a, k) for f in (w / np.pi, w / 4, w / 2, 0.75 * w, w) for a in (1.0, 1.5, 2.0)
                  for k in ((0.0, 0.0), (1 / 3, 2 / 15))]   # equidistant fisheye / ordinary-lens-like
    else:
        starts = [(f, a, k) for f in (w / 4, w / 2, 0.75 * w, w, 1.5 * w) for a in (1.0,)
                  for k in ((0.0, 0.0, 0.0), (-0.2, 0.0, 0.0))]
    best = None
    for f, aspect, k in starts:
        K = _K(f, f * aspect, w / 2, h / 2)
        D = np.array([*k, 0, 0.0]) if model == "fisheye" else np.array([k[0], k[1], 0, 0, k[2]])
        try:
            pose = _pose_from_homography(K, D, img, pitch, model)
            if pose is None:
                continue
            x0 = np.clip(np.r_[pose[0], pose[1], f, aspect, w / 2, h / 2, k], lb + 1e-6, ub - 1e-6)
            r = least_squares(resid_fixed, x0, bounds=(lb, ub), loss="soft_l1", f_scale=5.0, x_scale="jac", max_nfev=500)
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None
    p = best.x

    # 2) add the line clicks: where along its line each one is becomes an extra unknown
    along = np.zeros(0)
    if line_pts:
        li = np.array([[x, y] for x, y, _ in line_pts])
        lns = [ln for _, _, ln in line_pts]
        lo = np.array([ln["lo"] - LINE_MARGIN_M for ln in lns])
        hi = np.array([ln["hi"] + LINE_MARGIN_M for ln in lns])
        a0 = []
        for (x, y, ln), a, b in zip(line_pts, lo, hi):   # start: the nearest point of the line in the image
            s = np.linspace(a, b, 400)
            a0.append(s[np.argmin(np.hypot(*(proj(p, _line_xy(ln, s)) - [x, y]).T))])
        n_f, n_l = len(fixed), len(line_pts)

        def resid(q):
            pts = np.array([_line_xy(ln, [a])[0] for ln, a in zip(lns, q[n_cam:])])
            return np.r_[resid_fixed(q[:n_cam]), (proj(q[:n_cam], pts) - li).ravel()]

        sparsity = lil_matrix((2 * (n_f + n_l), n_cam + n_l), dtype=int)
        sparsity[:, :n_cam] = 1
        for j in range(n_l):
            sparsity[2 * (n_f + j):2 * (n_f + j) + 2, n_cam + j] = 1
        x0 = np.clip(np.r_[p, a0], np.r_[lb, lo] + 1e-6, np.r_[ub, hi] - 1e-6)
        try:
            r = least_squares(resid, x0, bounds=(np.r_[lb, lo], np.r_[ub, hi]), loss="soft_l1", f_scale=5.0,
                              jac_sparsity=sparsity, x_scale="jac", max_nfev=500)
            p, along = r.x[:n_cam], r.x[n_cam:]
        except (cv2.error, ValueError):
            return None
        rms = float(np.sqrt(np.mean(resid(r.x) ** 2)))
    else:
        rms = float(np.sqrt(np.mean(resid_fixed(p) ** 2)))
    f, aspect, cx, cy = (float(v) for v in p[6:10])
    fx, fy = f, f * aspect
    D = [float(p[10]), float(p[11]), 0.0, 0.0] if model == "fisheye" else [float(v) for v in _std_D(p)]
    lens = {"model": model, "K": _K(fx, fy, cx, cy).tolist(), "D": D,
            "P": _K(0.5 * fx, 0.5 * fy, cx, cy).tolist()}
    line_pitch = (np.array([_line_xy(ln, [a])[0] for (_, _, ln), a in zip(line_pts, along)])
                  if line_pts else np.empty((0, 2)))
    return lens, line_pitch, rms


# ----------------------------------------------------------------------------------- fitting
def _snap_lines(pmap: PitchMap, line_pts) -> np.ndarray:
    """Pitch points for line clicks under a mapping: the known coordinate from the line, the
    other from where the mapping puts the click (kept within the line)."""
    if not line_pts:
        return np.empty((0, 2))
    est = pmap.to_pitch(np.array([[x, y] for x, y, _ in line_pts]))
    out = []
    for (_, _, ln), e in zip(line_pts, est):
        a = e[1] if ln["axis"] == "x" else e[0]
        out.append(_line_xy(ln, [np.clip(a, ln["lo"] - LINE_MARGIN_M, ln["hi"] + LINE_MARGIN_M)])[0])
    return np.array(out)


def _with_lines(fixed: np.ndarray, line_pts, line_pitch: np.ndarray) -> np.ndarray:
    if not line_pts:
        return fixed
    return np.r_[fixed, np.c_[np.array([[x, y] for x, y, _ in line_pts]), line_pitch]]


def _loo(fixed, line_pts, line_pitch, lens, spline) -> np.ndarray:
    errs = np.full(len(fixed), np.nan)
    for i in range(len(fixed)):
        rest = _with_lines(np.delete(fixed, i, axis=0), line_pts, line_pitch)
        try:
            m = PitchMap(rest, lens=lens, spline=spline)
            errs[i] = float(np.linalg.norm(m.to_pitch(fixed[i:i + 1, :2])[0] - fixed[i, 2:]))
        except (ValueError, np.linalg.LinAlgError):
            pass
    return errs


def fit(clicks: dict[str, tuple[float, float]], image_size: tuple[int, int],
        pitch_size: tuple[float, float] = (105.0, 68.0),
        line_clicks: list[dict] | None = None) -> tuple[PitchMap, dict]:
    """clicks: landmark id -> (image x, y); line_clicks: [{"line": id, "x":, "y":}].
    Returns the chosen PitchMap and a report (model, errors per click, warnings)."""
    lm = {m["id"]: m for m in landmarks(*pitch_size)}
    ln = {m["id"]: m for m in lines(*pitch_size)}
    line_clicks = line_clicks or []
    unknown = sorted(set(clicks) - set(lm)) + sorted({c["line"] for c in line_clicks} - set(ln))
    if unknown:
        raise ValueError(f"unknown landmark(s) or line(s): {unknown}")
    ids = list(clicks)
    if len(ids) < MIN_POINTS:
        raise ValueError(f"click at least {MIN_POINTS} landmarks (you have {len(ids)})")
    fixed = np.array([[*clicks[i], lm[i]["x"], lm[i]["y"]] for i in ids], dtype=np.float64)
    if np.linalg.matrix_rank(np.c_[fixed[:, 2:], np.ones(len(fixed))]) < 3:
        raise ValueError("all clicked landmarks are on one line of the pitch: add some off that line")
    line_pts = [(float(c["x"]), float(c["y"]), ln[c["line"]]) for c in line_clicks]

    candidates = []   # (label, lens, spline, line pitch points)
    base = PitchMap(fixed)
    snapped = _snap_lines(base, line_pts)
    snapped = _snap_lines(PitchMap(_with_lines(fixed, line_pts, snapped)), line_pts)
    candidates += [("homography", None, False, snapped), ("homography + spline", None, True, snapped)]
    lens_rms = {}
    if len(ids) >= MIN_LENS_POINTS:
        # Both lens models; keep the one that fits all the clicks (lines included) best, in pixels.
        # (The leave-one-out check only sees landmarks, and can prefer a model that's worse at the
        # edges of the picture: seen on SoccerTrack panoramas.)
        fits = {}
        for model in LENS_MODELS:
            got = fit_lens(fixed, line_pts, image_size, model)
            if got is not None:
                fits[model] = got
                lens_rms[model] = got[2]
        if fits:
            model = min(fits, key=lambda m: fits[m][2])
            lens, line_pitch, _ = fits[model]
            name = "wide-angle lens" if model == "fisheye" else "lens"
            candidates += [(name, lens, False, line_pitch), (f"{name} + spline", lens, True, line_pitch)]

    warnings, tried = [], []
    if len(ids) < MIN_POINTS_CHECKED:
        label, lens, spline, line_pitch = candidates[0]
        err = np.full(len(ids), np.nan)
        warnings.append(f"Only {len(ids)} landmarks: the accuracy can't be checked. Click at least "
                        f"{MIN_POINTS_CHECKED} (8+ for wide-angle lenses), spread over the whole visible pitch.")
    else:
        scored = []
        for label, lens, spline, line_pitch in candidates:
            e = _loo(fixed, line_pts, line_pitch, lens, spline)
            if not np.isfinite(e).any():
                continue
            score = float(np.nanmedian(e) + 0.5 * np.nanpercentile(e, 90))
            tried.append({"model": label, "median_m": _r(np.nanmedian(e)), "max_m": _r(np.nanmax(e))})
            scored.append((score, (label, lens, spline, line_pitch, e)))
        # Prefer the lens model when it worked: it has the right shape for a real camera. The others
        # can bend through line points (whose place along the line they guessed) and look better in
        # the check than they are between points (seen on SoccerTrack: up to 15 m off).
        with_lens = [c for c in scored if c[1][1] is not None]
        without = [c for c in scored if c[1][1] is None]
        best_lens = min(with_lens, key=lambda c: c[0]) if with_lens else None
        best_plain = min(without, key=lambda c: c[0]) if without else None
        pick = best_lens if best_lens and (not best_plain or best_lens[0] < 2 * best_plain[0]) else best_plain
        label, lens, spline, line_pitch, err = pick[1]
    pmap = PitchMap(_with_lines(fixed, line_pts, line_pitch), lens=lens, image_size=image_size,
                    pitch_size=pitch_size, spline=spline)

    # Points at the edge of the clicks are naturally predicted less well (a corner left out has to be
    # guessed from points on one side), so only clear outliers are flagged: > 4 m and > 3x the typical.
    limit = max(BAD_CLICK_M, 3 * float(np.nanmedian(err))) if np.isfinite(err).any() else np.inf
    per_point = [{"id": i, "name": lm[i]["name"], "loo_error_m": _r(err[k]), "suspect": bool(err[k] > limit)}
                 for k, i in enumerate(ids)]
    for p in sorted((p for p in per_point if p["suspect"]), key=lambda p: -p["loo_error_m"])[:3]:
        warnings.append(f"Check \"{p['name']}\": the other points put it {p['loo_error_m']} m away. Wrong spot, or "
                        "the wrong point picked? If it's right, add more points near it.")
    per_line = []
    if line_pts:
        # How far (pixels) is each line click from its line as the fit draws it? Without the spline,
        # which would bend through every click. Only clear outliers are flagged.
        base = PitchMap(_with_lines(fixed, line_pts, line_pitch), lens=lens, image_size=image_size,
                        pitch_size=pitch_size, spline=False)
        offs = []
        for x, y, line in line_pts:
            drawn = base.to_image(_line_xy(line, np.linspace(line["lo"], line["hi"], 300)))
            offs.append(float(np.nanmin(np.hypot(drawn[:, 0] - x, drawn[:, 1] - y))))
        limit_px = max(10.0, 4 * float(np.median(offs)))
        for (x, y, line), off in zip(line_pts, offs):
            per_line.append({"line": line["id"], "name": line["name"], "off_line_px": _r(off), "suspect": off > limit_px})
        for q in sorted((q for q in per_line if q["suspect"]), key=lambda q: -q["off_line_px"])[:3]:
            warnings.append(f"A point on the {q['name'].lower()} is {q['off_line_px']:.0f} px from where that line "
                            "fits: check it's really on that line.")
    if np.ptp(fixed[:, 2]) < 0.5 * pitch_size[0] or np.ptp(fixed[:, 3]) < 0.5 * pitch_size[1]:
        warnings.append("The landmarks cover only part of the pitch: positions far from them will be less accurate.")
    if lens is None and len(ids) >= MIN_POINTS_CHECKED and _bends(fixed, line_pts, snapped):
        warnings.append("Straight lines look bent in this camera (wide-angle lens): click 8 or more landmarks "
                        "so the lens can be measured.")
    finite = np.isfinite(err)
    report = {"model": label, "points": len(ids), "line_points": len(line_pts),
              "loo_median_m": _r(np.nanmedian(err)) if finite.any() else None,
              "loo_max_m": _r(np.nanmax(err)) if finite.any() else None,
              "lens_rms_px": {m: _r(v) for m, v in lens_rms.items()},
              "tried": tried, "per_point": per_point, "per_line": per_line, "warnings": warnings}
    return pmap, report


def _bends(fixed, line_pts, snapped) -> bool:
    """Do the clicks disagree with a plain homography by a lot (a sign of lens bending)?"""
    m = PitchMap(_with_lines(fixed, line_pts, snapped))
    err = np.linalg.norm(m.to_pitch(fixed[:, :2]) - fixed[:, 2:], axis=1)
    return bool(np.median(err) > 1.5)


def overlay(pmap: PitchMap, image_size: tuple[int, int]) -> list[list[list[float]]]:
    """Pitch lines in image pixels (polylines), for drawing over the frame. Parts that land far
    outside the frame (or behind the camera) are cut."""
    w, h = image_size
    out = []
    for line in pitch_lines(*pmap.pitch_size):
        xy = pmap.to_image(line)
        back = pmap.to_pitch(xy)   # where the inverse failed, the round trip doesn't come back
        ok = (np.isfinite(xy).all(axis=1) & (np.linalg.norm(back - line, axis=1) < 0.5)
              & (xy[:, 0] > -0.5 * w) & (xy[:, 0] < 1.5 * w) & (xy[:, 1] > -0.5 * h) & (xy[:, 1] < 1.5 * h))
        run: list[list[float]] = []
        for good, p in zip(ok, xy):
            if good:
                run.append([round(float(p[0]), 1), round(float(p[1]), 1)])
            else:
                if len(run) > 1:
                    out.append(run)
                run = []
        if len(run) > 1:
            out.append(run)
    return out


def calibration_json(pmap: PitchMap, report: dict, name: str, video: str, frame_s: float,
                     clicks: dict, line_clicks: list[dict]) -> dict:
    return pmap.to_json(
        camera=name,
        source=f"clicked in the web app's calibration tool ({report['points']} landmarks, "
               f"{report['line_points']} line points, {report['model']}) on {video} at {frame_s:.1f} s",
        created=datetime.now().strftime("%Y-%m-%d"),
        check={"model": report["model"], "loo_median_m": report["loo_median_m"], "loo_max_m": report["loo_max_m"]},
        frame={"video": video, "time_s": frame_s},
        clicks={k: [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in clicks.items()},
        line_clicks=[{"line": c["line"], "x": round(float(c["x"]), 1), "y": round(float(c["y"]), 1)} for c in line_clicks])


def _r(v) -> float | None:
    v = float(v)
    return round(v, 2) if np.isfinite(v) else None
