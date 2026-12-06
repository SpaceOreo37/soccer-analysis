"""Fine-tune RF-DETR on a COCO-format dataset (e.g. from prepare_detection_data.py).

Runs in the WSL2 training environment on the GPU worker (scripts/setup_wsl_rocm.sh), --device cuda.
Starts from the pretrained COCO weights of the chosen size (Apache-2.0 sizes only: nano, small,
medium, large). RF-DETR evaluates on <dataset>/valid after each epoch and keeps:
    <out>/checkpoint_best_total.pth   best validation mAP (validation clips only, never test)
    <out>/last.ckpt                   latest state, for --resume after a crash or reboot
    <out>/checkpoint_<epoch>.ckpt     every --checkpoint-interval epochs
plus <out>/train_run.json (our settings + timing) and RF-DETR's own logs (metrics.csv, TensorBoard).

Example:
    .venv/bin/python scripts/train_detector.py --dataset data/soccertrack-v2/coco-tiles \\
        --out outputs/train/rfdetr-medium-st2 --epochs 10 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=SIZES, default="medium")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch-size x grad-accum")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-encoder", type=float, default=1.5e-4)
    parser.add_argument("--resolution", type=int, help="default: the model's own (Medium 576)")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--resume", action="store_true", help="continue from <out>/last.ckpt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    import rfdetr

    args.out.mkdir(parents=True, exist_ok=True)
    model = getattr(rfdetr, SIZES[args.size])()
    kwargs = dict(dataset_dir=str(args.dataset), output_dir=str(args.out), epochs=args.epochs,
                  batch_size=args.batch_size, grad_accum_steps=args.grad_accum, lr=args.lr,
                  lr_encoder=args.lr_encoder, num_workers=args.num_workers,
                  checkpoint_interval=args.checkpoint_interval, device=args.device, progress_bar="tqdm",
                  tensorboard=True, class_names=["player"])
    if args.resolution:
        kwargs["resolution"] = args.resolution
    if args.resume:
        last = args.out / "last.ckpt"
        if not last.exists():
            raise SystemExit(f"--resume: {last} not found")
        kwargs["resume"] = str(last)
    record = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "args": {k: str(v) for k, v in vars(args).items()},
              "rfdetr": rfdetr.__version__ if hasattr(rfdetr, "__version__") else None, "torch": torch.__version__,
              "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "host": platform.node()}
    (args.out / "train_run.json").write_text(json.dumps(record, indent=2))
    t0 = time.perf_counter()
    model.train(**kwargs)
    record["seconds"] = round(time.perf_counter() - t0, 1)
    record["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    (args.out / "train_run.json").write_text(json.dumps(record, indent=2))
    print(f"done in {record['seconds']} s -> {args.out}")


if __name__ == "__main__":
    main()
