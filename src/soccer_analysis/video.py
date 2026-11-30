"""Video reading (OpenCV) and H.264 writing (ffmpeg).

Frames are numpy arrays in OpenCV's BGR channel order. Models such as RF-DETR expect RGB,
so convert with ``cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`` before inference.

We write video by piping raw frames into the ``ffmpeg`` program, which encodes H.264
(plays in QuickTime and browsers). ffmpeg runs as a separate program, so its GPL license
doesn't affect ours (see docs/licensing.md).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int

    def as_dict(self) -> dict[str, float | int]:
        return {"width": self.width, "height": self.height, "fps": self.fps, "frames": self.frames}


def video_info(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        return VideoInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def iter_frames(path: Path, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) pairs."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        index = 0
        while max_frames is None or index < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            yield index, frame
            index += 1
    finally:
        cap.release()


class H264Writer:
    """Context manager: ``with H264Writer(path, w, h, fps) as out: out.write(frame)``."""

    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int = 23) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH (macOS: brew install ffmpeg)")
        if width % 2 or height % 2:
            raise ValueError(f"H.264 (yuv420p) needs even dimensions, got {width}x{height}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.size = (width, height)
        self._proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "fast", str(path)],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            raise ValueError(f"frame is {frame.shape[1]}x{frame.shape[0]}, writer expects {self.size}")
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def __enter__(self) -> H264Writer:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        code = self._proc.wait()
        if code != 0 and exc_type is None:
            raise RuntimeError(f"ffmpeg failed with exit code {code} writing {self.path}")
