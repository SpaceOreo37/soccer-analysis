"""Turn SoccerTrack v2 MOT clips + ground truth into an RF-DETR training set (COCO format, tiles).

What it does, per clip:
1. Reads every `--every`-th frame of the 4-minute clip (neighbouring frames are near-copies,
   so sampling keeps the set varied without wasting time on duplicates).
2. Cuts the frame into the SAME square tiles the detector sees at inference (tiling.py:
   5 tiles of 1080x1080 for a 4096x1080 panorama), so training and inference match.
3. Writes each tile as a JPEG plus its boxes in COCO format, one class: "player". A box cut by
   the tile edge is kept (clipped) if at least `--min-visible` of it is inside the tile.
   Referees, coaches and the ball are NOT labelled in SoccerTrack, so the model learns to
   ignore them (they are "background").

Output (RF-DETR / Roboflow layout):
    <out>/train/_annotations.coco.json + images, <out>/valid/... , <out>/meta.json

Split (SoccerTrack v2 official benchmark split): train = M1 M3 M4 M5 M6 M8, validation = M2 M10
(used to pick the best checkpoint), test = M7 M9 (128057, 132831): never used here; the script
refuses them unless --allow-test is given.

Example (on the GPU worker, in WSL):
    .venv/bin/python scripts/prepare_detection_data.py --every 25 --out data/soccertrack-v2/coco-tiles
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from soccer_analysis.evaluate import read_mot
from soccer_analysis.tiling import should_tile, tile_grid
from soccer_analysis.video import iter_frames, video_info

TRAIN = ["117092", "118575", "118576", "118577", "118578", "128058"]
VAL = ["117093", "132877"]
TEST = ["128057", "132831"]
CATEGORIES = [{"id": 1, "name": "player", "supercategory": "none"}]


def tile_boxes(boxes: np.ndarray, tile: tuple[int, int, int, int], min_visible: float) -> np.ndarray:
    """Full-frame xyxy boxes -> boxes in tile coordinates, clipped; drops mostly-outside ones."""
    x0, y0, x1, y1 = tile
    clipped = np.stack([np.clip(boxes[:, 0], x0, x1), np.clip(boxes[:, 1], y0, y1),
                        np.clip(boxes[:, 2], x0, x1), np.clip(boxes[:, 3], y0, y1)], axis=1)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    keep = (area > 0) & (inside >= min_visible * np.maximum(area, 1e-9)) & (inside > 4)
    return clipped[keep] - np.array([x0, y0, x0, y0], dtype=np.float64)


def process_clip(seq: str, gt_path: Path, video: Path, split_dir: Path, coco: dict, every: int,
                 frame_base: int, max_frames: int | None, min_visible: float, tiling: str, quality: int) -> dict:
    info = video_info(video)
    gt = read_mot(gt_path).with_columns((pl.col("frame") - frame_base).alias("frame"))
    by_frame = {f: g for (f,), g in gt.partition_by("frame", as_dict=True).items()}
    tiles = (tile_grid(info.width, info.height) if should_tile(info.width, info.height, tiling)
             else [(0, 0, info.width, info.height)])
    n_img = n_box = 0
    for index, frame in iter_frames(video, max_frames):
        if index % every or index not in by_frame:
            continue
        g = by_frame[index]
        boxes = np.stack([g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]], axis=1).astype(np.float64)
        for k, tile in enumerate(tiles):
            x0, y0, x1, y1 = tile
            name = f"{seq}_{index:05d}_t{k}.jpg"
            cv2.imwrite(str(split_dir / name), frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, quality])
            image_id = len(coco["images"])
            coco["images"].append({"id": image_id, "file_name": name, "width": x1 - x0, "height": y1 - y0})
            for bx in tile_boxes(boxes, tile, min_visible):
                w, h = float(bx[2] - bx[0]), float(bx[3] - bx[1])
                coco["annotations"].append({"id": len(coco["annotations"]), "image_id": image_id, "category_id": 1,
                                            "bbox": [round(float(bx[0]), 2), round(float(bx[1]), 2),
                                                     round(w, 2), round(h, 2)],
                                            "area": round(w * h, 2), "iscrowd": 0})
                n_box += 1
            n_img += 1
    return {"seq": seq, "video": f"{info.width}x{info.height}", "tiles_per_frame": len(tiles),
            "images": n_img, "boxes": n_box}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt-dir", type=Path, default=Path("data/soccertrack-v2/mot"))
    parser.add_argument("--clips-dir", type=Path, help="default: <gt-dir>/clips")
    parser.add_argument("--frame-base", type=int, default=0)
    parser.add_argument("--train", default=",".join(TRAIN), help="comma-separated clip ids")
    parser.add_argument("--val", default=",".join(VAL), help="comma-separated clip ids")
    parser.add_argument("--every", type=int, default=25, help="use every N-th frame (25 = one per second)")
    parser.add_argument("--val-every", type=int, help="default: 2 x --every")
    parser.add_argument("--max-frames", type=int, help="only read the first N frames of each clip (quick tests)")
    parser.add_argument("--min-visible", type=float, default=0.3, help="keep a cut box if this share is in the tile")
    parser.add_argument("--tiling", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-test", action="store_true", help="allow the test clips (never for training!)")
    args = parser.parse_args()

    splits = {"train": [s for s in args.train.split(",") if s], "valid": [s for s in args.val.split(",") if s]}
    used_test = sorted(set(TEST) & set(splits["train"] + splits["valid"]))
    if used_test and not args.allow_test:
        raise SystemExit(f"refusing to use test clips {used_test} (SoccerTrack v2 test split)")
    if set(splits["train"]) & set(splits["valid"]):
        raise SystemExit("a clip is in both train and valid")
    clips_dir = args.clips_dir or args.gt_dir / "clips"
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    t0 = time.perf_counter()
    meta = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "SoccerTrack v2 (CC BY 4.0)",
            "args": {k: str(v) for k, v in vars(args).items()}, "clips": {}}
    for split, seqs in splits.items():
        split_dir = args.out / split
        split_dir.mkdir(parents=True, exist_ok=True)
        coco = {"info": {"description": f"SoccerTrack v2 tiles, {split}"}, "categories": CATEGORIES,
                "images": [], "annotations": []}
        every = args.every if split == "train" else (args.val_every or 2 * args.every)
        for seq in seqs:
            t = time.perf_counter()
            stats = process_clip(seq, args.gt_dir / f"{seq}.txt", clips_dir / f"{seq}.mp4", split_dir, coco, every,
                                 args.frame_base, args.max_frames, args.min_visible, args.tiling, args.quality)
            stats.update(split=split, every=every, seconds=round(time.perf_counter() - t, 1))
            meta["clips"][seq] = stats
            print(f"{split:5} {seq}: {stats['images']} tiles, {stats['boxes']} boxes ({stats['seconds']} s)", flush=True)
        (split_dir / "_annotations.coco.json").write_text(json.dumps(coco))
    meta["seconds"] = round(time.perf_counter() - t0, 1)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out} in {meta['seconds']} s")


if __name__ == "__main__":
    main()
