"""Stage file formats shared by every pipeline stage.

Each stage writes into one *run directory* (``outputs/runs/<clip>/<run-name>/``):

    detect.json         manifest of the detection stage (video, model, thresholds, timing)
    frames.parquet      one row per video frame: frame index + time spent on it
    detections.parquet  one row per detected box (all boxes >= the save threshold)
    track.json          manifest of the tracking stage (tracker settings, summary)
    tracks.parquet      one row per tracked box: frame, track_id, box
    annotated.mp4       rendered from the files above (never from the models directly)

Why Parquet for the tables: they are long ("one row per box", ~3.4M rows for a full match),
and Parquet stores them column-by-column, compressed and typed. That makes a file ~10x
smaller than JSON that loads in milliseconds and can be filtered/grouped directly with polars.
Why JSON for manifests: they are small and meant to be read by humans.

This module only depends on numpy + polars so the YOLO baseline exporter (which runs in the
separate baseline environment, see scripts/export_yolo_detections.py) can write the exact
same format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

LABELS = ("person", "ball")

FRAMES_SCHEMA = {"frame": pl.Int32, "time_ms": pl.Float32}
DETECTIONS_SCHEMA = {
    "frame": pl.Int32,
    "x1": pl.Float32,
    "y1": pl.Float32,
    "x2": pl.Float32,
    "y2": pl.Float32,
    "confidence": pl.Float32,
    "label": pl.String,         # normalised label: "person" or "ball"
    "source_class": pl.String,  # the model's own class name, e.g. "sports ball", "goalkeeper"
}
TRACKS_SCHEMA = {
    "frame": pl.Int32,
    "track_id": pl.Int32,
    "x1": pl.Float32,
    "y1": pl.Float32,
    "x2": pl.Float32,
    "y2": pl.Float32,
    "confidence": pl.Float32,
}


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def timing_summary(time_ms: list[float], setup_seconds: float) -> dict[str, float]:
    """Summarise per-frame times. Frame 0 is excluded (includes warm-up).

    burst_fps: frames 1-50, when a cool fanless Mac still runs at full speed.
    sustained_fps: second half of the clip, after thermal throttling has set in.
    """
    t = np.asarray(time_ms[1:], dtype=np.float64) / 1000.0
    if len(t) == 0:
        return {"setup_seconds": round(setup_seconds, 2)}
    second_half = t[len(t) // 2:]
    return {
        "setup_seconds": round(setup_seconds, 2),
        "loop_seconds": round(float(np.sum(time_ms) / 1000.0), 2),
        "overall_fps": round(len(t) / float(t.sum()), 2),
        "burst_fps": round(min(50, len(t)) / float(t[:50].sum()), 2),
        "sustained_fps": round(len(second_half) / float(second_half.sum()), 2),
    }


class DetectionWriter:
    """Collects detections frame by frame, then writes frames.parquet + detections.parquet."""

    def __init__(self) -> None:
        self._frames: list[tuple[int, float]] = []
        self._chunks: list[pl.DataFrame] = []

    def add(
        self,
        frame: int,
        time_ms: float,
        xyxy: np.ndarray,
        confidence: np.ndarray,
        labels: list[str],
        source_classes: list[str],
    ) -> None:
        self._frames.append((frame, time_ms))
        if len(xyxy) == 0:
            return
        xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self._chunks.append(pl.DataFrame(
            {
                "frame": np.full(len(xyxy), frame, dtype=np.int32),
                "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3],
                "confidence": np.asarray(confidence, dtype=np.float32),
                "label": labels,
                "source_class": source_classes,
            },
            schema=DETECTIONS_SCHEMA,
        ))

    @property
    def time_ms(self) -> list[float]:
        return [t for _, t in self._frames]

    def write(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        frames = pl.DataFrame(self._frames, schema=FRAMES_SCHEMA, orient="row")
        detections = pl.concat(self._chunks) if self._chunks else pl.DataFrame(schema=DETECTIONS_SCHEMA)
        frames.write_parquet(run_dir / "frames.parquet")
        detections.write_parquet(run_dir / "detections.parquet")


def read_frames(run_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(run_dir / "frames.parquet")


def read_detections(run_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(run_dir / "detections.parquet")


def read_tracks(run_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(run_dir / "tracks.parquet")


def boxes_by_frame(df: pl.DataFrame, n_frames: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Split a detections/tracks table into per-frame (xyxy, confidence, track_id) arrays.

    Frames with no rows get empty arrays, so the result always has n_frames entries.
    """
    empty = (np.empty((0, 4), np.float32), np.empty(0, np.float32), None)
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = [empty] * n_frames
    has_ids = "track_id" in df.columns
    for (frame,), group in df.sort("frame").group_by("frame", maintain_order=True):
        if not 0 <= frame < n_frames:
            continue
        out[frame] = (
            group.select("x1", "y1", "x2", "y2").to_numpy().astype(np.float32),
            group["confidence"].to_numpy().astype(np.float32),
            group["track_id"].to_numpy() if has_ids else None,
        )
    return out
