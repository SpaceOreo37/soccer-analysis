"""Stage 1: detection with RF-DETR (pretrained COCO weights, Apache-2.0 sizes only).

Input:  a video.
Output: <run_dir>/detect.json, frames.parquet, detections.parquet (see tables.py).

Only two COCO classes are kept: "person" (players, referees, coaches... the COCO model can't
tell them apart) and "sports ball". Everything else is dropped.
"""

from __future__ import annotations

import platform
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from soccer_analysis.tables import DetectionWriter, timing_summary, write_json
from soccer_analysis.tiling import TILE_MIN_ASPECT, TILE_OVERLAP, predict_tiled, should_tile, tile_grid
from soccer_analysis.video import iter_frames, video_info

# Only the core-package sizes, which are Apache-2.0 (XL/2XL ship separately in `rfdetr_plus`
# under Roboflow's PML-1.0 license, which our licensing rules don't allow).
RFDETR_SIZES = {
    "nano": "RFDETRNano",      # 384 px input
    "small": "RFDETRSmall",    # 512 px
    "medium": "RFDETRMedium",  # 576 px
    "large": "RFDETRLarge",    # 704 px
}
# Default size (decided 2026-11-30 after the Phase 1 comparison: 3x YOLO's speed on the Mac,
# steadiest tracks; revisit after fine-tuning).
DEFAULT_SIZE = "medium"

# RF-DETR's pretrained models output *COCO category IDs* (1..90, with gaps), NOT indexes into
# the 80-name `model.class_names` list. Looking IDs up in that list shifts every label
# (person -> "bicycle", sports ball -> "surfboard"). Use rfdetr's COCO_CLASSES dict instead.
COCO_PERSON = 1
COCO_SPORTS_BALL = 37
KEEP = {COCO_PERSON: "person", COCO_SPORTS_BALL: "ball"}

# Save low-confidence boxes too: ByteTrack's second matching stage uses them to keep tracks
# alive through occlusions. Later stages apply their own (higher) thresholds.
SAVE_THRESHOLD = 0.1
# Per-class "operating point" used by later stages (tracking, rendering, stats).
# person: RF-DETR's own predict() default. ball: lower (decided 2026-11-30), because pretrained
# RF-DETR scores the small ball low: at 0.5 Medium found it in 39% of frames, at 0.3 in 67%.
OPERATING_THRESHOLD = {"person": 0.5, "ball": 0.3}


def run_detection(
    video: Path,
    run_dir: Path,
    size: str = DEFAULT_SIZE,
    device: str = "mps",
    save_threshold: float = SAVE_THRESHOLD,
    max_frames: int | None = None,
    tiling: str = "auto",
    weights: Path | None = None,
) -> Path:
    """tiling: "auto" (tile frames at least 2:1 wide, e.g. panoramas; not 16:9), "on" or "off".

    weights: a fine-tuned checkpoint (scripts/train_detector.py, e.g. checkpoint_best_total.pth)
    instead of the pretrained COCO weights. Our fine-tuned models have one class, "player", so
    every box they output is kept as a person; they don't detect the ball.
    """
    import rfdetr  # heavy import (torch); keep it inside the function
    import torch
    from rfdetr.assets.coco_classes import COCO_CLASSES

    if size not in RFDETR_SIZES:
        raise ValueError(f"size must be one of {sorted(RFDETR_SIZES)}, got {size!r}")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS (Apple GPU) not available; use --device cpu")

    info = video_info(video)
    n_frames = min(info.frames, max_frames) if max_frames else info.frames
    tiles = tile_grid(info.width, info.height) if should_tile(info.width, info.height, tiling) else None
    if tiles:
        print(f"  tiling: {len(tiles)} tiles of {tiles[0][2] - tiles[0][0]}x{tiles[0][3] - tiles[0][1]} px", flush=True)

    t0 = time.perf_counter()
    if weights is not None:
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(f"weights not found: {weights}")
        model = getattr(rfdetr, RFDETR_SIZES[size])(pretrain_weights=str(weights), device=device)
    else:
        model = getattr(rfdetr, RFDETR_SIZES[size])(device=device)
    config = model.model_config
    setup_seconds = time.perf_counter() - t0

    writer = DetectionWriter()
    t_prev = time.perf_counter()
    for index, frame in iter_frames(video, max_frames=n_frames):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV gives BGR, RF-DETR expects RGB
        if tiles:
            det = predict_tiled(model, rgb, save_threshold, tiles)
        else:
            det = model.predict(rgb, threshold=save_threshold, include_source_image=False)
        if weights is None:
            det = det[np.isin(det.class_id, list(KEEP))]
            labels = [KEEP[int(c)] for c in det.class_id]
            sources = [COCO_CLASSES[int(c)] for c in det.class_id]
        else:  # fine-tuned, single class "player"
            labels = ["person"] * len(det)
            sources = ["player"] * len(det)
        now = time.perf_counter()
        writer.add(
            frame=index,
            time_ms=(now - t_prev) * 1000.0,  # whole iteration: decode + convert + inference
            xyxy=det.xyxy,
            confidence=det.confidence,
            labels=labels,
            source_classes=sources,
        )
        t_prev = now
        if index % 50 == 0:
            print(f"  detect {index}/{n_frames} frames", flush=True)

    writer.write(run_dir)
    manifest = {
        "stage": "detect",
        "run_name": run_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_video": str(video),
        "video": {**info.as_dict(), "frames_processed": len(writer.time_ms)},
        "detector": {
            "name": f"rfdetr-{size}",
            "family": "rfdetr",
            "size": size,
            "resolution": config.resolution,
            "weights": Path(str(config.pretrain_weights)).name,
            "license": getattr(config, "license", "unknown"),
            "fine_tuned": str(weights) if weights is not None else None,
            "kept_classes": ({"person": "COCO 1 'person'", "ball": "COCO 37 'sports ball'"} if weights is None
                             else {"person": "all classes of the fine-tuned model (player)"}),
        },
        "tiling": {
            "mode": tiling,
            "enabled": bool(tiles),
            "tiles": tiles or [],
            "overlap": TILE_OVERLAP,
            "min_aspect": TILE_MIN_ASPECT,
        },
        "save_threshold": save_threshold,
        "operating_threshold": dict(OPERATING_THRESHOLD),
        "device": device,
        "timing": timing_summary(writer.time_ms, setup_seconds),
        "versions": {p: version(p) for p in ("rfdetr", "torch", "supervision")},
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
    }
    write_json(run_dir / "detect.json", manifest)
    return run_dir
