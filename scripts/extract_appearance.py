"""Compute shirt-colour histograms (appearance stage) for cached evaluation runs.

For each clip: reads <run-dir>/<seq>/detect.json + detections.parquet and the video
<gt-dir>/clips/<seq>.mp4, writes <run-dir>/<seq>/appearance.parquet + appearance.json
(see src/soccer_analysis/appearance.py). CPU only; several clips run in parallel.

On the GPU worker, as a background job from the Mac:
    uv run python scripts/remote_job.py start appearance \\
        --fetch "outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto/*/appearance.*" -- \\
        scripts/extract_appearance.py --gt-dir data/soccertrack-v2/mot \\
        --run-dir outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def one(seq: str, gt_dir: Path, run_dir: Path) -> tuple[str, dict]:
    from soccer_analysis.appearance import run_appearance

    t = time.perf_counter()
    run_appearance(gt_dir / "clips" / f"{seq}.mp4", run_dir / seq)
    info = json.loads((run_dir / seq / "appearance.json").read_text())
    info["wall_seconds"] = round(time.perf_counter() - t, 1)
    return seq, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt-dir", type=Path, required=True, help="folder with clips/<seq>.mp4")
    parser.add_argument("--run-dir", type=Path, required=True, help="run folder with <seq>/detections.parquet")
    parser.add_argument("--sequences", help="comma-separated subset (default: every <seq> folder with detections)")
    parser.add_argument("--workers", type=int, default=4, help="clips processed in parallel")
    parser.add_argument("--device", help="ignored (remote_job.py adds --device)")
    args = parser.parse_args()

    seqs = (args.sequences.split(",") if args.sequences
            else sorted(p.parent.name for p in args.run_dir.glob("*/detections.parquet")))
    if not seqs:
        raise SystemExit(f"No <seq>/detections.parquet in {args.run_dir}")
    print(f"{len(seqs)} clips, {args.workers} in parallel", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, s, args.gt_dir, args.run_dir) for s in seqs]
        for fut in as_completed(futures):
            seq, info = fut.result()
            print(f"  {seq}: {info['described']:,} boxes described, {info['fps']} fps, "
                  f"{info['wall_seconds']} s", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
