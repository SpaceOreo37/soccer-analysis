"""Stage 2: multi-object tracking of persons with ByteTrack (Roboflow `trackers`, Apache-2.0).

Input:  <run_dir>/detect.json + detections.parquet (from any detector: RF-DETR or the YOLO
        baseline export; that's what lets us compare detectors with the *same* tracker).
Output: <run_dir>/track.json + tracks.parquet.

How ByteTrack works, briefly: a Kalman filter predicts where each existing track's box will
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


def run_tracking(
    run_dir: Path,
    lost_track_buffer: int = 30,
    minimum_consecutive_frames: int = 2,
    minimum_iou_threshold: float = 0.1,
    dedupe_iou: float = 0.7,
    pitch: Path | None = None,
) -> Path:
    import supervision as sv
    from trackers import ByteTrackTracker

    detect = read_json(run_dir / "detect.json")
    n_frames = detect["video"]["frames_processed"]
    fps = detect["video"]["fps"]
    # Each detector at its own default operating point (its confidence scores aren't
    # comparable across models): RF-DETR 0.5, the YOLO baseline 0.25.
    threshold = detect["operating_threshold"]["person"]

    config = {
        "lost_track_buffer": lost_track_buffer,
        "frame_rate": fps,
        "track_activation_threshold": threshold,
        "high_conf_det_threshold": threshold,
        "minimum_consecutive_frames": minimum_consecutive_frames,
        "minimum_iou_threshold": minimum_iou_threshold,
    }
    tracker = ByteTrackTracker(**config)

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
        tracked = tracker.update(dets)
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
    tracks.write_parquet(run_dir / "tracks.parquet")
    write_json(run_dir / "track.json", {
        "stage": "track",
        "run_name": run_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "tracker": "ByteTrackTracker (trackers)",
        "config": config,
        "input": "detections.parquet (label == 'person')",
        "dedupe_iou": dedupe_iou,
        "pitch_filter": pitch_info,
        "unique_track_ids": int(tracks["track_id"].n_unique()) if len(tracks) else 0,
        "seconds": round(seconds, 2),
        "versions": {p: version(p) for p in ("trackers", "supervision")},
    })
    return run_dir
