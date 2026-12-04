"""Evaluate our pipeline on a MOT-format labelled dataset (e.g. SoccerTrack v2 `mot/`).

Expected layout (SoccerTrack v2):
    <gt-dir>/<seq>.txt          ground truth (MOT text format)
    <gt-dir>/clips/<seq>.mp4    the matching video

For each sequence: detect (cached; use --redetect to redo) -> track -> write our tracks as a
MOT file. Then score all sequences with HOTA / MOTA / IDF1 (see soccer_analysis/evaluate.py
for what each metric means).

Outputs: outputs/eval/<dataset>/<run-name>/
    <seq>/             our stage files (detect.json, detections.parquet, tracks.parquet)
    gt/<seq>.txt       ground truth, cut to the frames we processed
    tracker/<seq>.txt  our tracks in MOT format
    results-<tag>.json, results-<tag>.md, config-<tag>.json

Run on the GPU worker (gladiator), from the repo root:
    .venv\\Scripts\\python.exe scripts\\evaluate_mot.py --gt-dir data\\soccertrack-v2\\mot --device cuda
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import polars as pl

from soccer_analysis.appearance import run_appearance
from soccer_analysis.detect import DEFAULT_SIZE, RFDETR_SIZES, run_detection
from soccer_analysis.evaluate import (SUMMARY_COLUMNS, evaluate, frames_processed, read_mot, tracks_to_mot,
                                      write_mot)
from soccer_analysis.track import DEFAULT_SPACE, DEFAULT_TRACKER, SPACES, TRACKERS, run_tracking

REPO_ROOT = Path(__file__).resolve().parents[1]


def int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt-dir", type=Path, required=True, help="folder with <seq>.txt and clips/<seq>.mp4")
    parser.add_argument("--dataset", help="name for the output folder (default: parent folder of --gt-dir)")
    parser.add_argument("--size", choices=sorted(RFDETR_SIZES), default=DEFAULT_SIZE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-name",
                        help="default: rfdetr-<size>-tiling-<mode>[-pitch][-<tracker>][-stitch][-colour][-gated]")
    parser.add_argument("--tiling", choices=["auto", "on", "off"], default="auto",
                        help="auto: tile very wide frames (>= 2:1, e.g. panoramas), not 16:9 video")
    parser.add_argument("--pitch-dir", type=Path,
                        help="folder with <seq>.json pitch outlines (configs/pitch/<dataset>): drop people off "
                             "the pitch before tracking; run name gets '-pitch'")
    parser.add_argument("--calib-dir", type=Path,
                        help="folder with <seq>.json pitch calibrations (configs/calib/<dataset>): positions in "
                             "metres (pitch_x/pitch_y); the tracker uses them (--space); run name gets '-gated'")
    parser.add_argument("--space", choices=SPACES,
                        help=f"gated: image boxes + a penalty for matches far apart on the pitch; pitch: track "
                             f"boxes in metres; image: ignore the calibration when tracking "
                             f"(default: {DEFAULT_SPACE} with --calib-dir, else image)")
    parser.add_argument("--pitch-filter-args", type=json.loads, default=None,
                        help='pitch filter with a calibration (metres, per track), e.g. '
                             '\'{"margin_m": 5, "track_margin_m": 1, "track_min_frac": 0.5}\'; '
                             '\'{"mode": "outline"}\' = the old per-box image filter')
    parser.add_argument("--space-args", type=json.loads, default=None,
                        help='settings for --space, e.g. gated \'{"gate_m": 3, "weight": 0.05}\', '
                             'pitch \'{"box_m": 1.0, "box_frac": 0.1}\'')
    parser.add_argument("--detections-from",
                        help="reuse cached detections from this run name (default with --pitch-dir: the same run "
                             "without '-pitch'), so only tracking + scoring re-run")
    parser.add_argument("--tracker", default=DEFAULT_TRACKER, choices=sorted(TRACKERS),
                        help=f"default {DEFAULT_TRACKER} (+ its tuned settings); bytetrack was the earlier default")
    parser.add_argument("--tracker-args", type=json.loads, default=None,
                        help='extra tracker settings as JSON, e.g. \'{"lost_track_buffer": 125}\'')
    parser.add_argument("--colour", action=argparse.BooleanOptionalAction, default=True,
                        help="use shirt colours (appearance stage) when stitching: split swaps, colour-checked joins; "
                             "on by default, --no-colour to turn off")
    parser.add_argument("--stitch", action=argparse.BooleanOptionalAction, default=True,
                        help="re-join broken tracks afterwards (stitch.py); on by default, --no-stitch to turn off")
    parser.add_argument("--stitch-args", type=json.loads, default=None, help="stitching settings as JSON")
    parser.add_argument("--sequences", help="comma-separated subset (default: all)")
    parser.add_argument("--max-frames", type=int, help="only the first N frames of each clip (smoke tests)")
    parser.add_argument("--redetect", action="store_true", help="re-run detection even if cached")
    parser.add_argument("--weights", type=Path, help="fine-tuned RF-DETR checkpoint instead of pretrained COCO")
    parser.add_argument("--person-threshold", type=float,
                        help="person confidence threshold for tracking (default: the detector's, 0.5); "
                             "run name gets -thr<value>")
    parser.add_argument("--colour-min-conf", type=float,
                        help="compute shirt colours for person boxes down to this confidence (default: the "
                             "operating threshold, 0.5); needed to try lower tracker thresholds")
    parser.add_argument("--weights-tag", help="name for --weights in run names (default: its folder name)")
    parser.add_argument("--frame-base", type=int, default=1, help="first frame number in the ground truth")
    parser.add_argument("--scored-classes", type=int_list, default=[1], help="GT class IDs to score, e.g. 1")
    parser.add_argument("--distractor-classes", type=int_list, default=[],
                        help="GT class IDs whose matched detections are ignored (neither TP nor FP)")
    parser.add_argument("--tag", help="name for this result set, e.g. all / test (default: all, or custom "
                                      "when --sequences is given); files: results-<tag>.json/.md")
    args = parser.parse_args()

    gt_dir = args.gt_dir.resolve()
    dataset = args.dataset or gt_dir.parent.name
    # Detections are cached in the base folder; each tracking variant gets its own folder (with a
    # copy of the detections) so results of different trackers never overwrite each other. The old
    # ByteTrack runs kept the plain base name.
    weights_tag = (args.weights_tag or args.weights.resolve().parent.name) if args.weights else None
    base_name = f"rfdetr-{args.size}" + (f"-{weights_tag}" if weights_tag else "") + f"-tiling-{args.tiling}"
    metre_pitch = bool(args.pitch_dir and args.calib_dir and (args.pitch_filter_args or {}).get("mode") != "outline")
    variant = (("-pitchm" if metre_pitch else "-pitch") if args.pitch_dir else "") + \
              ("" if args.tracker == "bytetrack" and not args.stitch else f"-{args.tracker}") + \
              ("-stitch" if args.stitch else "") + ("-colour" if args.stitch and args.colour else "")
    space = args.space or (DEFAULT_SPACE if args.calib_dir else "image")
    if args.calib_dir:
        variant += {"gated": "-gated", "pitch": "-pitchspace", "image": "-calib"}[space]
    if args.person_threshold is not None:
        variant += f"-thr{args.person_threshold:g}"
    run_name = args.run_name or base_name + variant
    detections_from = args.detections_from or (base_name if run_name != base_name else None)
    out = REPO_ROOT / "outputs" / "eval" / dataset / run_name
    sequences = (args.sequences.split(",") if args.sequences
                 else sorted(p.stem for p in gt_dir.glob("*.txt") if (gt_dir / "clips" / f"{p.stem}.mp4").exists()))
    if not sequences:
        raise SystemExit(f"No <seq>.txt with a matching clips/<seq>.mp4 in {gt_dir}")
    if args.pitch_dir:  # fail early rather than silently scoring some clips unfiltered
        missing = [s for s in sequences if not (args.pitch_dir / f"{s}.json").exists()]
        if missing:
            raise SystemExit(f"No pitch outline in {args.pitch_dir} for: {', '.join(missing)}")
    if args.calib_dir:
        missing = [s for s in sequences if not (args.calib_dir / f"{s}.json").exists()]
        if missing:
            raise SystemExit(f"No pitch calibration in {args.calib_dir} for: {', '.join(missing)}")

    timings: dict[str, dict[str, float]] = {}
    for seq in sequences:
        video = gt_dir / "clips" / f"{seq}.mp4"
        run_dir = out / seq
        print(f"=== {seq}", flush=True)
        t = time.perf_counter()
        # Detections live in the base folder (det_dir) and are copied into this run's folder.
        det_dir = out.parent / detections_from / seq if detections_from else run_dir
        cached = det_dir / "detect.json"
        if cached.exists() and not args.redetect:
            mode = json.loads(cached.read_text()).get("tiling", {}).get("mode", "off")  # old runs: no tiling
            if mode != args.tiling:
                print(f"  cached detections used tiling={mode}, requested {args.tiling}: re-detecting", flush=True)
        if args.redetect or not cached.exists() or \
                json.loads(cached.read_text()).get("tiling", {}).get("mode", "off") != args.tiling:
            run_detection(video, det_dir, size=args.size, device=args.device, max_frames=args.max_frames,
                          tiling=args.tiling, weights=args.weights)
        if args.stitch and args.colour and not (det_dir / "appearance.parquet").exists():
            print("  computing shirt colours (appearance stage)", flush=True)
            run_appearance(video, det_dir, min_confidence=args.colour_min_conf)
        if det_dir != run_dir:
            run_dir.mkdir(parents=True, exist_ok=True)
            for name in ("detect.json", "frames.parquet", "detections.parquet", "appearance.parquet"):
                if (det_dir / name).exists():
                    shutil.copy2(det_dir / name, run_dir / name)
            print(f"  using detections from {detections_from}", flush=True)
        detect_s = time.perf_counter() - t
        t = time.perf_counter()
        run_tracking(run_dir, pitch=args.pitch_dir / f"{seq}.json" if args.pitch_dir else None,
                     tracker=args.tracker, tracker_args=args.tracker_args,
                     stitch=args.stitch, stitch_args=args.stitch_args, colour=args.colour,
                     calib=args.calib_dir / f"{seq}.json" if args.calib_dir else None, space=space,
                     space_args=args.space_args, pitch_filter_args=args.pitch_filter_args,
                     person_threshold=args.person_threshold)
        track_s = time.perf_counter() - t

        n = frames_processed(run_dir)
        rows = tracks_to_mot(run_dir, out / "tracker" / f"{seq}.txt", frame_base=args.frame_base)
        gt = read_mot(gt_dir / f"{seq}.txt").filter(pl.col("frame") < args.frame_base + n)
        # Ground truth with empty class/confidence columns (-1, e.g. SoccerTrack v2) would match no
        # scored class: treat those rows as scored class 1 / conf 1. Real 0 flags ("ignore") stay.
        gt = gt.with_columns(
            pl.when(pl.col("cls") == -1).then(1).otherwise(pl.col("cls")).alias("cls"),
            pl.when(pl.col("conf") == -1).then(1).otherwise(pl.col("conf")).alias("conf"),
        )
        write_mot(gt, out / "gt" / f"{seq}.txt")
        detect_json = json.loads((run_dir / "detect.json").read_text())
        timings[seq] = {"frames": n, "detect_seconds": round(detect_s, 1), "track_seconds": round(track_s, 1),
                        "detect_fps": detect_json["timing"].get("overall_fps")}
        cached = " (cached)" if detect_s < 1 else ""
        print(f"  {n} frames | {rows} tracked boxes | {len(gt)} GT boxes | detect {detect_s:.0f} s{cached} | "
              f"track {track_s:.1f} s", flush=True)

    tag = args.tag or ("custom" if args.sequences else "all")
    gt_eval, tr_eval = out / f"_eval-{tag}" / "gt", out / f"_eval-{tag}" / "tracker"
    for d in (gt_eval, tr_eval):  # score exactly the selected sequences
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.txt"):
            old.unlink()
    for seq in sequences:
        (gt_eval / f"{seq}.txt").write_bytes((out / "gt" / f"{seq}.txt").read_bytes())
        (tr_eval / f"{seq}.txt").write_bytes((out / "tracker" / f"{seq}.txt").read_bytes())
    result = evaluate(gt_eval, tr_eval, args.scored_classes, args.distractor_classes)
    table = result.table(columns=SUMMARY_COLUMNS)
    print("\n" + table)

    config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset,
        "gt_dir": str(gt_dir),
        "run_name": run_name,
        "tag": tag,
        "sequences": sequences,
        "detector": f"rfdetr-{args.size}",
        "weights": str(args.weights) if args.weights else None,
        "person_threshold": args.person_threshold,
        "device": args.device,
        "max_frames": args.max_frames,
        "tiling": args.tiling,
        "pitch_dir": str(args.pitch_dir) if args.pitch_dir else None,
        "detections_from": detections_from,
        "calib_dir": str(args.calib_dir) if args.calib_dir else None,
        "space": space,
        "space_args": args.space_args,
        "pitch_filter_args": args.pitch_filter_args,
        "tracker": args.tracker,
        "tracker_args": args.tracker_args,
        "stitch": args.stitch,
        "stitch_args": args.stitch_args,
        "colour": args.stitch and args.colour,
        "frame_base": args.frame_base,
        "scored_classes": args.scored_classes,
        "distractor_classes": args.distractor_classes,
        "iou_threshold_clear_identity": 0.5,
        "timings": timings,
    }
    (out / f"config-{tag}.json").write_text(json.dumps(config, indent=2) + "\n")
    result.save(out / f"results-{tag}.json")
    (out / f"results-{tag}.md").write_text(
        f"# {dataset}: {run_name} ({tag})\n\nCreated {config['created']} on device `{args.device}`; "
        f"scored GT classes {args.scored_classes}, distractor classes {args.distractor_classes}.\n\n"
        f"```\n{table}\n```\n"
    )
    print(f"\nSaved {out / f'results-{tag}.json'} and results-{tag}.md")


if __name__ == "__main__":
    main()
