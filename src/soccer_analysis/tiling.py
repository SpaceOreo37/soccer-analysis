"""Tiled detection for very wide frames (e.g. 4096x1080 panoramas).

RF-DETR resizes every input to a square (576x576 for Medium). For a normal 16:9 frame that's
fine, but a 4096x1080 panorama gets squashed ~7x sideways, so 20 px-wide players end up ~3 px
wide and the boxes come out loose (SoccerTrack v2 baseline: boxes 32% too wide).

Tiling cuts a wide frame into overlapping **square tiles** (side = frame height), runs the
detector on all tiles in one batch, shifts the boxes back to full-frame coordinates and merges:
1. Boxes touching an *inner* tile edge are dropped: they are cut-off players. Because the
   overlap is wider than any player, the same player is complete in the neighbouring tile.
2. Remaining duplicates (players fully inside the overlap of two tiles) are merged with
   per-class non-maximum suppression.

Used automatically when width / height >= TILE_MIN_ASPECT (2.0); 16:9 video (1.78), such as
ordinary match video, is not tiled. Our own code (Apache-2.0) + supervision's NMS (MIT).
"""

from __future__ import annotations

import math

import numpy as np

TILE_MIN_ASPECT = 2.0   # tile frames at least this wide (16:9 = 1.78 is not tiled)
TILE_OVERLAP = 0.2      # fraction of the tile side shared with the neighbour (216 px at 1080 px)
EDGE_MARGIN_PX = 2.0    # a box within this distance of an inner tile edge counts as cut off
MERGE_IOU = 0.5         # NMS threshold for duplicates in overlap areas


def should_tile(width: int, height: int, mode: str = "auto") -> bool:
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"tiling mode must be auto, on or off, got {mode!r}")
    if mode == "off":
        return False
    if mode == "on":
        return width != height
    return width / height >= TILE_MIN_ASPECT


def tile_grid(width: int, height: int, overlap: float = TILE_OVERLAP) -> list[tuple[int, int, int, int]]:
    """Square tiles (x0, y0, x1, y1) along the long side, evenly spaced, covering the frame exactly."""
    side = min(width, height)
    long = max(width, height)
    if long <= side:
        return [(0, 0, width, height)]
    n = math.ceil((long - side) / (side * (1 - overlap))) + 1
    starts = np.linspace(0, long - side, n).round().astype(int)
    if width >= height:
        return [(int(s), 0, int(s) + side, height) for s in starts]
    return [(0, int(s), width, int(s) + side) for s in starts]


def drop_inner_edge_boxes(xyxy: np.ndarray, tile: tuple[int, int, int, int], width: int, height: int,
                          margin: float = EDGE_MARGIN_PX) -> np.ndarray:
    """Boolean mask of boxes to KEEP (full-frame coords): drop boxes touching an inner tile edge."""
    x0, y0, x1, y1 = tile
    keep = np.ones(len(xyxy), dtype=bool)
    if x0 > 0:
        keep &= xyxy[:, 0] > x0 + margin
    if x1 < width:
        keep &= xyxy[:, 2] < x1 - margin
    if y0 > 0:
        keep &= xyxy[:, 1] > y0 + margin
    if y1 < height:
        keep &= xyxy[:, 3] < y1 - margin
    return keep


def predict_tiled(model, rgb: np.ndarray, threshold: float, tiles: list[tuple[int, int, int, int]]):
    """Run `model.predict` on all tiles in one batch and merge into one supervision Detections."""
    import supervision as sv

    height, width = rgb.shape[:2]
    crops = [np.ascontiguousarray(rgb[y0:y1, x0:x1]) for x0, y0, x1, y1 in tiles]
    results = model.predict(crops, threshold=threshold, include_source_image=False)
    parts = []
    for det, tile in zip(results, tiles):
        if len(det) == 0:
            continue
        det.xyxy = det.xyxy + np.array([tile[0], tile[1], tile[0], tile[1]], dtype=det.xyxy.dtype)
        det = det[drop_inner_edge_boxes(det.xyxy, tile, width, height)]
        if len(det):
            parts.append(det)
    if not parts:
        return sv.Detections.empty()
    merged = sv.Detections.merge(parts)
    return merged.with_nms(threshold=MERGE_IOU, class_agnostic=False)
