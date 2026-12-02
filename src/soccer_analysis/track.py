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

Optional pitch filter (`pitch=`, see pitch.py): person boxes whose foot point is outside the
pitch outline (+ a small margin) are removed before tracking, so benches, coaches and
spectators never become tracks.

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
) -> Path:
    """`tracker`: a key of TRACKERS. `tracker_args`: extra constructor arguments that override
    the defaults below (e.g. {"lost_track_buffer": 125})."""
    import inspect

    import supervision as sv
    import trackers

    detect = read_json(run_dir / "detect.json")
    n_frames = detect["video"]["frames_processed"]
    fps = detect["video"]["fps"]
    # Each detector at its own default operating point (its confidence scores aren't
    # comparable across models): RF-DETR 0.5, the YOLO baseline 0.25.
    threshold = detect["operating_threshold"]["person"]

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
    tracker_obj = tracker_class(**config)

    persons = read_detections(run_dir).filter(pl.col("label") == "person")
    per_frame = boxes_by_frame(persons, n_frames)

    pitch_info = None
    if pitch is not None:
        from soccer_analysis.pitch import MARGIN_FRAC, MIN_MARGIN_PX, check_size, load_pitch, on_pitch
        outline = load_pitch(pitch)
        check_size(outline, detect["video"]["width"], detect["video"]["height"], pitch)
        removed = 0
        filtered = []
        for xyxy, conf, extra in per_frame:
            keep = on_pitch(xyxy, outline["polygon"])
            removed += int((~keep).sum())
            filtered.append((xyxy[keep], conf[keep], None if extra is None else extra[keep]))
        per_frame = filtered
        pitch_info = {"file": str(pitch), "margin_frac": MARGIN_FRAC, "min_margin_px": MIN_MARGIN_PX,
                      "boxes_removed": removed, "boxes_in": len(persons)}

    rows: list[pl.DataFrame] = []
    t0 = time.perf_counter()
    for frame, (xyxy, conf, _) in enumerate(per_frame):
        dets = sv.Detections(xyxy=xyxy.astype(np.float32), confidence=conf,
                             class_id=np.zeros(len(xyxy), dtype=int))
        if len(dets) > 1:
            dets = dets.with_nms(threshold=dedupe_iou, class_agnostic=True)
        tracked = tracker_obj.update(dets)
        if len(tracked) == 0 or tracked.tracker_id is None:
            continue
        ok = tracked.tracker_id >= 0  # unconfirmed tracks come back with id -1
        if not ok.any():
            continue
        b = tracked.xyxy[ok].astype(np.float32)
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
    stitch_info = None
    if stitch:  # offline: re-join broken tracks (see stitch.py)
        from soccer_analysis.stitch import attach_colour, stitch_tracks
        if colour:  # shirt colours from the appearance stage: split swaps + colour-checked joins
            from soccer_analysis.appearance import load_appearance
            appearance = load_appearance(run_dir)
            if appearance is None:
                raise FileNotFoundError(f"colour=True needs {run_dir / 'appearance.parquet'} (appearance stage)")
            tracks = attach_colour(tracks, appearance)
        tracks, stitch_info = stitch_tracks(tracks, fps, **(stitch_args or {}))
        tracks = tracks.cast(TRACKS_SCHEMA)
    tracks.write_parquet(run_dir / "tracks.parquet")
    write_json(run_dir / "track.json", {
        "stage": "track",
        "run_name": run_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "tracker": f"{TRACKERS[tracker]} (trackers)",
        "tracker_args": {**TRACKER_DEFAULTS.get(tracker, {}), **(tracker_args or {})},
        "config": {k: v if isinstance(v, (int, float, str, bool)) else type(v).__name__ for k, v in config.items()},
        "input": "detections.parquet (label == 'person')",
        "dedupe_iou": dedupe_iou,
        "pitch_filter": pitch_info,
        "stitch": stitch_info,
        "unique_track_ids": int(tracks["track_id"].n_unique()) if len(tracks) else 0,
        "seconds": round(seconds, 2),
        "versions": {p: version(p) for p in ("trackers", "supervision")},
    })
    return run_dir
