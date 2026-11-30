"""Stage 3: annotated video, drawn only from saved stage files (never re-running a model).

Input:  the source video + <run_dir>/detect.json, detections.parquet (ball), tracks.parquet.
Output: <run_dir>/annotated.mp4 (H.264).

Also: side_by_side() puts two annotated videos next to each other for comparisons.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import polars as pl

from soccer_analysis.tables import boxes_by_frame, read_detections, read_json, read_tracks
from soccer_analysis.video import H264Writer, iter_frames, video_info

BALL_COLOR_HEX = "#FFD700"


def _header(frame: np.ndarray, text: str, height: int = 36) -> None:
    """Draw a dark bar with white text across the top of the frame (in place)."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], height), (25, 25, 25), thickness=-1)
    cv2.putText(frame, text, (10, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def render_run(video: Path, run_dir: Path, out: Path | None = None, title: str | None = None) -> Path:
    import supervision as sv

    detect = read_json(run_dir / "detect.json")
    n_frames = detect["video"]["frames_processed"]
    ball_threshold = detect["operating_threshold"]["ball"]
    title = title or detect["detector"]["name"]
    out = out or run_dir / "annotated.mp4"

    tracks = boxes_by_frame(read_tracks(run_dir), n_frames)
    balls = boxes_by_frame(
        read_detections(run_dir).filter((pl.col("label") == "ball") & (pl.col("confidence") >= ball_threshold)),
        n_frames,
    )

    ellipse = sv.EllipseAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)
    label = sv.LabelAnnotator(text_scale=0.45, text_padding=3, text_position=sv.Position.BOTTOM_CENTER,
                              color_lookup=sv.ColorLookup.TRACK)
    triangle = sv.TriangleAnnotator(color=sv.Color.from_hex(BALL_COLOR_HEX), base=18, height=15,
                                    position=sv.Position.TOP_CENTER, outline_thickness=1)

    info = video_info(video)
    with H264Writer(out, info.width, info.height, info.fps) as writer:
        for index, frame in iter_frames(video, max_frames=n_frames):
            xyxy, conf, ids = tracks[index]
            people = sv.Detections(xyxy=xyxy, confidence=conf, class_id=np.zeros(len(xyxy), dtype=int),
                                   tracker_id=ids if ids is not None else np.empty(0, dtype=int))
            ball_xyxy, ball_conf, _ = balls[index]
            ball = sv.Detections(xyxy=ball_xyxy, confidence=ball_conf, class_id=np.zeros(len(ball_xyxy), dtype=int))

            canvas = frame.copy()
            if len(people):
                canvas = ellipse.annotate(canvas, people)
                canvas = label.annotate(canvas, people, labels=[str(i) for i in people.tracker_id])
            if len(ball):
                canvas = triangle.annotate(canvas, ball)
            _header(canvas, f"{title}  |  tracked persons: {len(people)}  |  ball: "
                            f"{'yes' if len(ball) else 'no'}  |  frame {index}")
            writer.write(canvas)
    return out


def side_by_side(left: Path, right: Path, out: Path, left_title: str, right_title: str,
                 half_width: int = 960) -> Path:
    """Stack two videos horizontally (each scaled to half_width), with a title bar above each."""
    info = video_info(left)
    half_height = round(info.height * half_width / info.width / 2) * 2
    bar = 44
    with H264Writer(out, 2 * half_width, half_height + bar, info.fps) as writer:
        for (_, a), (_, b) in zip(iter_frames(left), iter_frames(right)):
            halves = []
            for img, text in ((a, left_title), (b, right_title)):
                small = cv2.resize(img, (half_width, half_height), interpolation=cv2.INTER_AREA)
                top = np.full((bar, half_width, 3), 25, dtype=np.uint8)
                cv2.putText(top, text, (10, bar - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                            cv2.LINE_AA)
                halves.append(np.vstack([top, small]))
            frame = np.hstack(halves)
            cv2.line(frame, (half_width, 0), (half_width, frame.shape[0]), (255, 255, 255), 2)
            writer.write(frame)
    return out
