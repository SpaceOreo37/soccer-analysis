"""Stage 2: multi-object tracking of persons (Roboflow `trackers`, Apache-2.0).

Default (decided 2026-12-01): **OC-SORT** (lost_track_buffer 150, GIoU) + offline **stitching**
(stitch.py). On SoccerTrack v2 it beat ByteTrack (test HOTA 33.7 -> 36.3, ID switches -60%).
OC-SORT is like ByteTrack below but corrects its motion model with the actual detections
after an occlusion ("observation-centric"), so tracks survive players crossing better; it uses
only detections at or above the operating threshold (no low-confidence second pass).
Other trackers: `tracker="bytetrack" | "cbiou" | "botsort" | "sort"`.
Stitching uses **shirt colours** by default (`colour=True`, decided 2026-12-01): it needs
<run_dir>/appearance.parquet from the appearance stage (appearance.py), which needs the video.

Input:  <run_dir>/detect.json + detections.parquet (from any detector: RF-DETR or the YOLO
        baseline export; that's what lets us compare detectors with the *same* tracker).
Output: <run_dir>/track.json + tracks.parquet.

How ByteTrack (the earlier default) works, briefly: a Kalman filter predicts where each existing track's box will
be in the next frame. Detections are then matched to those predictions by box overlap (IoU),
first the confident ones, then, in a second pass, the low-confidence ones, which often belong
to partly hidden players. Unmatched confident detections start new tracks. A track that goes
unmatched is kept for `lost_track_buffer` frames before it's dropped, so a briefly hidden
player can get their old ID back.

Before tracking, near-identical person boxes (IoU > `dedupe_iou`) are merged with class-agnostic
NMS. Detectors with several person-like classes (the YOLO baseline: player / goalkeeper /
referee) run NMS per class, so one person can come out as two boxes once we relabel them all
"person"; the tracker would then flip that person between two IDs. RF-DETR (a set-prediction
model) doesn't produce such duplicates, so for it this is a no-op.

Optional pitch filter (`pitch=`, see pitch.py): without a calibration, person boxes whose foot
point is outside the pitch outline (+ a small margin) are removed before tracking, so benches,
coaches and spectators never become tracks. With a calibration (default then), it works in
metres and per track: a 5 m margin per box before tracking, then tracks that are mostly not
inside the lines are dropped after stitching (`pitch_filter_args`, see pitch.py).

Optional **pitch calibration** (`calib=`, see calibration.py; fixed cameras): every track box
gets its position on the pitch in metres (`pitch_x`, `pitch_y` in tracks.parquet; used by the
radar view, radar.py), and the tracker uses it, depending on `space`:
- "gated" (default with a calibration, decided 2026-12-02): the tracker still matches image
  boxes, but the box similarity (GIoU) loses `GATE_WEIGHT` for every metre beyond `GATE_M`
  between the predicted and the detected foot point on the pitch. Two players who overlap in
  the image while standing metres apart (one behind the other) are then less likely to swap.
  SoccerTrack v2, 8 non-test clips: HOTA 41.97 -> 42.41.
- "pitch": the tracker is given, for each person, a box around their foot point *in metres*
  instead of their image box (at least `PITCH_BOX_M`, larger where the position is uncertain:
  foot point +- `PITCH_BOX_FRAC` x box height mapped to metres; on the far side 1 px ~ 0.5 m of
  depth). Worse on SoccerTrack (best 39.5 vs 42.0): the image box's size and shape help tell
  neighbours apart, and foot points of partly hidden players are metres off on the far side.
  The tracker returns the input detections, so each pitch box is mapped back to its image box.
- "image": the calibration is only used for pitch_x/pitch_y.
Stitching still measures in box heights by default (metres were worse; see stitch.py).

The ball is not tracked here. A tiny, fast ball needs a different approach (later phase).
"""

from __future__ import annotations

import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from soccer_analysis.tables import TRACKS_SCHEMA, boxes_by_frame, read_detections, read_json, write_json

# Motion-only trackers from Roboflow `trackers` (Apache-2.0) that work on saved detections.
TRACKERS = {
    "bytetrack": "ByteTrackTracker",
    "ocsort": "OCSORTTracker",
    "cbiou": "CBIoUTracker",
    "botsort": "BoTSORTTracker",
    "sort": "SORTTracker",
}
DEFAULT_TRACKER = "ocsort"
# Per-tracker defaults chosen on the 8 non-test SoccerTrack v2 clips; `tracker_args` override them.
TRACKER_DEFAULTS = {"ocsort": {"lost_track_buffer": 150, "iou": "giou"}}
# Tracking on the pitch (space="pitch"): size of each person's box in metres (see the docstring).
PITCH_BOX_M = 1.0
PITCH_BOX_FRAC = 0.1
# The tracker's motion filter (Kalman) has noise settings made for pixel-sized numbers, so pitch
# positions are given to it as a top-down "radar image" with this many pixels per metre.
PITCH_PX_PER_M = 20.0
SPACES = ("image", "pitch", "gated")
DEFAULT_SPACE = "gated"  # with a calibration (decided 2026-12-02 on the 8 non-test clips)


GATE_M = 3.0          # space="gated": metres between foot points allowed for free ...
GATE_WEIGHT = 0.05    # ... and the similarity lost for every metre beyond that (tuned on the 8 non-test clips)


def make_gated_similarity(inner, pmap, gate_m: float = GATE_M, weight: float = GATE_WEIGHT):
    """Box similarity (e.g. GIoU) minus `weight` per metre that the two foot points are apart on
    the pitch beyond `gate_m`. Two boxes that overlap in the image but belong to people standing
    metres apart (one behind the other) then don't match."""
    from scipy.spatial.distance import cdist
    from trackers.utils.iou import BaseIoU

    class PitchGated(BaseIoU):
        def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
            sim = inner.compute(boxes_1, boxes_2)
            d = cdist(pmap.feet_to_pitch(boxes_1), pmap.feet_to_pitch(boxes_2))
            return sim - weight * np.clip(d - gate_m, 0, None)

        def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
            return inner.normalize_for_fusion(similarity_matrix)

    return PitchGated()


def pitch_boxes(xyxy: np.ndarray, pmap, box_m: float = PITCH_BOX_M, box_frac: float = PITCH_BOX_FRAC,
                px_per_m: float = PITCH_PX_PER_M) -> np.ndarray:
    """Image boxes (N, 4) -> boxes on the pitch (N, 4), centred on the foot point, in pitch
    metres x `px_per_m`."""
    if len(xyxy) == 0:
        return np.empty((0, 4), dtype=np.float32)
    xyxy = np.asarray(xyxy, dtype=np.float64)
    foot = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)
    r = (box_frac * (xyxy[:, 3] - xyxy[:, 1]))[:, None]
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.float64)
    pts = pmap.to_pitch((foot[:, None, :] + offsets[None] * r[:, :, None]).reshape(-1, 2)).reshape(-1, 5, 2)
    centre = pts[:, 0]
    half = np.maximum(np.abs(pts[:, 1:] - centre[:, None]).max(axis=1), box_m / 2)
    return (np.concatenate([centre - half, centre + half], axis=1) * px_per_m).astype(np.float32)


def run_tracking(
    run_dir: Path,
    lost_track_buffer: int = 30,
    minimum_consecutive_frames: int = 2,
    minimum_iou_threshold: float = 0.1,
    dedupe_iou: float = 0.7,
    pitch: Path | None = None,
    tracker: str = DEFAULT_TRACKER,
    tracker_args: dict | None = None,
    stitch: bool = True,
    stitch_args: dict | None = None,
    colour: bool = True,
    calib: Path | None = None,
    space: str | None = None,
    space_args: dict | None = None,
    pitch_filter_args: dict | None = None,
    person_threshold: float | None = None,
) -> Path:
    """`tracker`: a key of TRACKERS. `tracker_args`: extra constructor arguments that override
    the defaults below (e.g. {"lost_track_buffer": 125}). `calib`: pitch calibration JSON
    (calibration.py). `space`: "pitch" (default with a calibration) or "image" (track image
    boxes, the default without one). `space_args`: {"box_m": .., "box_frac": ..} for "pitch".
    `pitch_filter_args` (pitch filter with a calibration): {"margin_m", "track_margin_m",
    "track_min_frac", "track_stage"}, or {"mode": "outline"} for the old per-box image filter;
    {"calib_only": true} = the metre filter without an outline file (only the calibration).
    `person_threshold`: overrides the detector's person operating threshold (detect.json), e.g.
    for a fine-tuned detector whose confidence scores are on a different scale."""
    import inspect

    import supervision as sv
    import trackers

    detect = read_json(run_dir / "detect.json")
    n_frames = detect["video"]["frames_processed"]
    fps = detect["video"]["fps"]
    # Each detector at its own default operating point (its confidence scores aren't
    # comparable across models): RF-DETR 0.5, the YOLO baseline 0.25.
    threshold = person_threshold if person_threshold is not None else detect["operating_threshold"]["person"]

    tracker_class = getattr(trackers, TRACKERS[tracker])
    accepted = inspect.signature(tracker_class.__init__).parameters
    config = {
        "lost_track_buffer": lost_track_buffer,
        "frame_rate": fps,
        "track_activation_threshold": threshold,
        "high_conf_det_threshold": threshold,
        "minimum_consecutive_frames": minimum_consecutive_frames,
        "minimum_iou_threshold": minimum_iou_threshold,
        "enable_cmc": False,  # camera-motion compensation needs the video frames; off for saved detections
    }
    config = {k: v for k, v in config.items() if k in accepted}  # each tracker takes a different subset
    for k, v in {**TRACKER_DEFAULTS.get(tracker, {}), **(tracker_args or {})}.items():
        if k == "iou" and isinstance(v, str):  # box-overlap measure by name: iou, giou, diou, ciou, biou
            v = getattr(trackers, {"iou": "IoU", "giou": "GIoU", "diou": "DIoU", "ciou": "CIoU", "biou": "BIoU"}[v])()
        if k not in accepted:
            raise ValueError(f"{TRACKERS[tracker]} has no argument {k!r}")
        config[k] = v
    pmap = None
    if calib is not None:
        from soccer_analysis.calibration import check_size, load_pitch_map
        pmap = load_pitch_map(calib)
        check_size(pmap, detect["video"]["width"], detect["video"]["height"], calib)
    space = space or (DEFAULT_SPACE if pmap is not None else "image")
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}, not {space!r}")
    if space != "image" and pmap is None:
        raise ValueError(f"space={space!r} needs a pitch calibration (calib=)")
    if space == "pitch":
        box_args = {"box_m": PITCH_BOX_M, "box_frac": PITCH_BOX_FRAC, "px_per_m": PITCH_PX_PER_M, **(space_args or {})}
    elif space == "gated":
        box_args = {"gate_m": GATE_M, "weight": GATE_WEIGHT, **(space_args or {})}
        if "iou" not in accepted:
            raise ValueError(f"{TRACKERS[tracker]} has no box-similarity setting to gate")
        config["iou"] = make_gated_similarity(config.get("iou") or trackers.IoU(), pmap, **box_args)
    tracker_obj = tracker_class(**config)

    persons = read_detections(run_dir).filter(pl.col("label") == "person")
    per_frame = boxes_by_frame(persons, n_frames)

    pitch_info = None
    from soccer_analysis import pitch as pitchmod
    pf = {"mode": "metres" if pmap is not None else "outline", "margin_m": pitchmod.MARGIN_M,
          "track_margin_m": pitchmod.TRACK_MARGIN_M, "track_min_frac": pitchmod.TRACK_MIN_FRAC,
          "track_stage": pitchmod.TRACK_STAGE, **(pitch_filter_args or {})}
    if pf["mode"] not in ("metres", "outline"):
        raise ValueError(f"pitch filter mode must be 'metres' or 'outline', not {pf['mode']!r}")
    if pf["mode"] == "metres" and pmap is None:
        raise ValueError("the metre pitch filter needs a pitch calibration (calib=)")
    if pf["track_stage"] not in ("before", "after"):
        raise ValueError(f"track_stage must be 'before' or 'after', not {pf['track_stage']!r}")
    # The metre filter needs only the calibration; historically it ran only when an outline file was
    # also given. {"calib_only": true} turns it on without one (own cameras: no outline file).
    metre_filter = pf["mode"] == "metres" and pmap is not None and (pitch is not None or bool(pf.get("calib_only")))
    if pitch is not None or metre_filter:
        if pitch is not None:
            outline = pitchmod.load_pitch(pitch)
            pitchmod.check_size(outline, detect["video"]["width"], detect["video"]["height"], pitch)
        removed = 0
        filtered = []
        for xyxy, conf, extra in per_frame:
            if metre_filter:  # wide margin in metres: players stepping out for a throw-in stay tracked
                keep = pitchmod.outside_lines_m(pmap.feet_to_pitch(xyxy), *pmap.pitch_size) <= pf["margin_m"]
            else:
                keep = pitchmod.on_pitch(xyxy, outline["polygon"])
            removed += int((~keep).sum())
            filtered.append((xyxy[keep], conf[keep], None if extra is None else extra[keep]))
        per_frame = filtered
        if metre_filter:
            pitch_info = {"file": str(pitch) if pitch is not None else None, **pf, "boxes_removed": removed,
                          "boxes_in": len(persons)}
        else:
            pitch_info = {"file": str(pitch), "mode": "outline", "margin_frac": pitchmod.MARGIN_FRAC,
                          "min_margin_px": pitchmod.MIN_MARGIN_PX, "boxes_removed": removed,
                          "boxes_in": len(persons)}

    def track_filter(t: pl.DataFrame) -> pl.DataFrame:
        """Per-track pitch decision: drop tracks that are mostly off the pitch."""
        t, n_tracks, n_boxes = pitchmod.drop_off_pitch_tracks(t, pf["track_margin_m"], pf["track_min_frac"],
                                                              *pmap.pitch_size)
        pitch_info.update({"tracks_removed": n_tracks, "track_boxes_removed": n_boxes})
        return t

    rows: list[pl.DataFrame] = []
    t0 = time.perf_counter()
    for frame, (xyxy, conf, _) in enumerate(per_frame):
        dets = sv.Detections(xyxy=xyxy.astype(np.float32), confidence=conf,
                             class_id=np.zeros(len(xyxy), dtype=int))
        if len(dets) > 1:
            dets = dets.with_nms(threshold=dedupe_iou, class_agnostic=True)
        if space == "pitch":  # the tracker sees boxes on the pitch; the image boxes ride along in `data`
            dets = sv.Detections(xyxy=pitch_boxes(dets.xyxy, pmap, **box_args), confidence=dets.confidence,
                                 class_id=dets.class_id, data={"image_xyxy": dets.xyxy})
        tracked = tracker_obj.update(dets)
        if len(tracked) == 0 or tracked.tracker_id is None:
            continue
        ok = tracked.tracker_id >= 0  # unconfirmed tracks come back with id -1
        if not ok.any():
            continue
        b = (tracked.data["image_xyxy"] if space == "pitch" else tracked.xyxy)[ok].astype(np.float32)
        rows.append(pl.DataFrame(
            {
                "frame": np.full(int(ok.sum()), frame, dtype=np.int32),
                "track_id": tracked.tracker_id[ok].astype(np.int32),
                "x1": b[:, 0], "y1": b[:, 1], "x2": b[:, 2], "y2": b[:, 3],
                "confidence": (tracked.confidence[ok] if tracked.confidence is not None
                               else np.ones(int(ok.sum()))).astype(np.float32),
            },
            schema=TRACKS_SCHEMA,
        ))
    seconds = time.perf_counter() - t0

    tracks = pl.concat(rows) if rows else pl.DataFrame(schema=TRACKS_SCHEMA)
    if pmap is not None:
        tracks = add_pitch_positions(tracks, pmap)
    if metre_filter and pf["track_stage"] == "before":
        tracks = track_filter(tracks)
    stitch_info = None
    if stitch:  # offline: re-join broken tracks (see stitch.py)
        from soccer_analysis.stitch import attach_colour, stitch_tracks
        if colour:  # shirt colours from the appearance stage: split swaps + colour-checked joins
            from soccer_analysis.appearance import load_appearance
            appearance = load_appearance(run_dir)
            if appearance is None:
                raise FileNotFoundError(f"colour=True needs {run_dir / 'appearance.parquet'} (appearance stage)")
            tracks = attach_colour(tracks, appearance)
        # Stitching measures distances in box heights; stitch_args {"metres": true} (worse on SoccerTrack) or
        # {"veto_base_m": ..} use the pitch positions
        tracks, stitch_info = stitch_tracks(tracks, fps, **(stitch_args or {}))
        tracks = tracks.cast(TRACKS_SCHEMA)
        if pmap is not None:  # stitching drops pitch_x/y; re-map every box, including gap-filled ones
            tracks = add_pitch_positions(tracks, pmap)
    if metre_filter and pf["track_stage"] == "after":
        tracks = track_filter(tracks)
    tracks.write_parquet(run_dir / "tracks.parquet")
    write_json(run_dir / "track.json", {
        "stage": "track",
        "run_name": run_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "tracker": f"{TRACKERS[tracker]} (trackers)",
        "tracker_args": {**TRACKER_DEFAULTS.get(tracker, {}), **(tracker_args or {})},
        "person_threshold": threshold,
        "config": {k: v if isinstance(v, (int, float, str, bool)) else type(v).__name__ for k, v in config.items()},
        "input": "detections.parquet (label == 'person')",
        "dedupe_iou": dedupe_iou,
        "pitch_filter": pitch_info,
        "calibration": pmap.info() if pmap is not None else None,
        "space": space,
        **({"space_args": box_args} if space != "image" else {}),
        "stitch": stitch_info,
        "unique_track_ids": int(tracks["track_id"].n_unique()) if len(tracks) else 0,
        "seconds": round(seconds, 2),
        "versions": {p: version(p) for p in ("trackers", "supervision")},
    })
    return run_dir


def add_pitch_positions(tracks: pl.DataFrame, pmap) -> pl.DataFrame:
    """Add pitch_x / pitch_y (metres) = each box's foot point mapped onto the pitch."""
    xy = pmap.feet_to_pitch(tracks.select("x1", "y1", "x2", "y2").to_numpy())
    return tracks.with_columns(pl.Series("pitch_x", xy[:, 0], dtype=pl.Float32),
                               pl.Series("pitch_y", xy[:, 1], dtype=pl.Float32))
