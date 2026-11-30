"""Export the YOLO baseline's player detections in our stage-file format (for comparisons only).

Runs Roboflow's `football-player-detection.pt` (Ultralytics YOLOv8, AGPL-3.0, learning
baseline only) in the separate baseline environment and writes detect.json, frames.parquet and
detections.parquet exactly like our RF-DETR detection stage. Our own tracking and rendering
stages can then run on these detections, so a comparison only differs in the detector.

Classes: ball -> "ball"; goalkeeper, player, referee -> "person".
Uses the same settings as Phase 0's PLAYER_DETECTION mode (imgsz=1280); the operating threshold
is Ultralytics' default 0.25. Boxes down to 0.1 are saved for ByteTrack's second stage.

    python scripts/export_yolo_detections.py --source data/clips/2e57b9_0_20s.mp4
    # -> outputs/runs/2e57b9_0_20s/yolo-baseline/
"""

from __future__ import annotations

import sys
from pathlib import Path

from _baseline_env import REPO_ROOT, ensure_baseline_env

ensure_baseline_env(__file__)

import argparse  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from importlib.metadata import version  # noqa: E402

import cv2  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "src"))  # our Apache-2.0 file-format helpers (numpy + polars only)
from soccer_analysis.tables import DetectionWriter, timing_summary, write_json  # noqa: E402

MODEL = REPO_ROOT / "third_party/sports/examples/soccer/data/football-player-detection.pt"
LABELS = {"ball": "ball", "goalkeeper": "person", "player": "person", "referee": "person"}
IMGSZ = 1280
SAVE_THRESHOLD = 0.1
OPERATING_THRESHOLD = 0.25  # Ultralytics' default conf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--run-name", default="yolo-baseline")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()

    from ultralytics import YOLO

    source = args.source.resolve()
    run_dir = REPO_ROOT / "outputs" / "runs" / source.stem / args.run_name
    cap = cv2.VideoCapture(str(source))
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = min(total, args.max_frames) if args.max_frames else total

    t0 = time.perf_counter()
    model = YOLO(str(MODEL)).to(device=args.device)
    names = model.names
    setup_seconds = time.perf_counter() - t0

    writer = DetectionWriter()
    t_prev = time.perf_counter()
    for index in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        result = model(frame, imgsz=IMGSZ, conf=SAVE_THRESHOLD, verbose=False)[0]  # YOLO takes BGR
        boxes = result.boxes
        cls = boxes.cls.cpu().numpy().astype(int)
        src = [names[c] for c in cls]
        now = time.perf_counter()
        writer.add(index, (now - t_prev) * 1000.0, boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                   [LABELS[s] for s in src], src)
        t_prev = now
        if index % 50 == 0:
            print(f"  detect {index}/{n_frames} frames", flush=True)
    cap.release()

    writer.write(run_dir)
    write_json(run_dir / "detect.json", {
        "stage": "detect",
        "run_name": run_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_video": str(source.relative_to(REPO_ROOT)) if source.is_relative_to(REPO_ROOT) else str(source),
        "video": {"width": width, "height": height, "fps": fps, "frames": total,
                  "frames_processed": len(writer.time_ms)},
        "detector": {
            "name": "yolo-baseline",
            "family": "ultralytics-yolov8 (Roboflow sports example)",
            "imgsz": IMGSZ,
            "weights": MODEL.name,
            "license": "AGPL-3.0 (learning baseline only, never shipped)",
            "kept_classes": {"person": "goalkeeper + player + referee", "ball": "ball"},
        },
        "save_threshold": SAVE_THRESHOLD,
        "operating_threshold": {"person": OPERATING_THRESHOLD, "ball": OPERATING_THRESHOLD},
        "device": args.device,
        "timing": timing_summary(writer.time_ms, setup_seconds),
        "versions": {p: version(p) for p in ("ultralytics", "torch", "supervision")},
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
    })
    print(f"Wrote {run_dir}")


if __name__ == "__main__":
    main()
