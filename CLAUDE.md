# CLAUDE.md — soccer-analysis

## What this project is
An open-source, AI-powered soccer match analysis web app for **amateur, youth, and high school
teams**. Coaches upload match video and get back the results below. **Inputs (owner, 2026-12-06): fixed
stadium cameras and handheld / student-filmed video. Don't assume Veo** (the owner's team doesn't
use it). A moving camera changes the visible part of the pitch every frame; a fixed one doesn't.
Results:
- match stats,
- a 2D radar/minimap of player positions,
- eventually per-player coaching tips, each linked to the video clips that support it.

Long-term stack: Python computer-vision pipeline → job queue → worker on the owner's own GPU
machine → web frontend. **Now (2026-12-06): a private, local-only web app** (FastAPI + plain
HTML/JS, no npm: Next.js fails our license rules, see `docs/licensing.md`; owner chose
Python-only for now). No public deployment, no cloud.

Repo: https://github.com/SpaceOreo37/soccer-analysis (branch `main`).

**Current phase: Phase 1 (in progress).** Our own RF-DETR + ByteTrack pipeline exists in
`src/` and has been compared to the YOLO baseline (2026-11-30). The first fine-tuned detector
(RF-DETR Medium on SoccerTrack, trained in WSL2 on the GPU worker) exists since 2026-12-03. See the
roadmap below and `docs/devlog.md` for history.

## How to work with the owner
- The owner wants to **learn**, not just get results. Briefly
  explain what each step does and why, especially environments, git, and how the CV pipeline
  works.
- If something fails, troubleshoot it yourself first. If truly stuck, explain the problem in
  plain language and offer options.
- The project is **Apache-2.0** (decided 2026-11-25). Follow the licensing rules below.
- Add a dated entry to `docs/devlog.md` for each work session: what was done, what worked,
  what broke, and numbers.
- **End-of-task summaries for the owner:** short and in plain language. Put **decisions the
  owner needs to make at the top**, use **at most ~8 bullets** in total, and leave technical
  details (tables of numbers, bug write-ups, file lists) to the devlog. Link the devlog entry
  instead of repeating it. (This is about the final summary; brief "what and why" explanations
  while working are still wanted.)

## Machines and private settings
**Machine-specific and personal values never go in git.** The real SSH host, repo path on the
worker and devices are in **`configs/local.toml`** (gitignored; template
`configs/local.example.toml`; loaded by `src/soccer_analysis/settings.py`). Personal context for
Claude is in `CLAUDE.local.md` (gitignored). Below, `<worker>` = the worker's SSH host alias and
`<repo>` = its repo path, both from `configs/local.toml`. The pre-commit hook blocks the local
files, tokens/keys, private and Tailscale IPs, home-folder paths, personal emails and the values
in `configs/local.toml` (`.githooks/pre-commit --all` audits every tracked file).

| Machine | Role | PyTorch device | Notes |
|---|---|---|---|
| MacBook Air M2, 24 GB, **fanless** | Development | `mps` | Only process **short clips** (≤30 s). It slows down when it gets hot (thermal throttling). |
| Windows PC (**the GPU worker**), AMD RX 7900 XTX, 31 GB RAM | Remote GPU worker (full matches), controlled from the Mac over SSH | `cuda` (AMD's ROCm build of PyTorch uses the `cuda` API; device 0 = RX 7900 XTX) | Set up 2026-11-30. See "Remote GPU worker" below. |
| GPU worker, **WSL2 distro `rocm`** (Ubuntu 24.04) | **Training** (ROCm on Windows has no training support) | `cuda` | Set up 2026-12-03. See "Training in WSL2" below. |

Python is pinned to **3.12** (`.python-version`, `requires-python`) on both machines so they match.

## Environments (two, both managed by uv, both Python 3.12)
They're separate because they need incompatible `supervision` versions: the YOLO example
only works with `<0.28`, and `trackers`/`rfdetr` need `>=0.31`/`>=0.29`.

| | **Main** | **YOLO baseline** |
|---|---|---|
| For | Everything in `src/` and our own scripts (RF-DETR, trackers, Phase 1+) | Only `scripts/run_baseline.py` (Roboflow's example, learning only) |
| Defined in (tracked) | `pyproject.toml` + `uv.lock` | `baseline/pyproject.toml` + `baseline/uv.lock` |
| Lives in (gitignored) | `.venv/` | `third_party/baseline-venv/` |
| Key packages | `rfdetr`, `trackers`, `supervision>=0.31`, `matplotlib` | `ultralytics` (AGPL), `sports`, `supervision>=0.26,<0.28` |
| Build / refresh | `uv sync` | `scripts/setup_baseline.sh` (= `UV_PROJECT_ENVIRONMENT="$PWD/third_party/baseline-venv" uv sync --project baseline --locked` from the repo root; the path **must be absolute**, otherwise uv resolves it under `baseline/`) |
| Activate (macOS) | `source .venv/bin/activate` | `source third_party/baseline-venv/bin/activate` |
| Activate (Windows) | `.venv\Scripts\activate` | `third_party\baseline-venv\Scripts\activate` |
| Run without activating | `uv run python …` | not needed, see below |
| Add a package | `uv add <pkg>` (check its license first!) | edit `baseline/pyproject.toml`, then `uv lock --project baseline` and rerun the setup script |

**Which one to use:** almost always the **main** environment. The baseline environment is
only for re-running the YOLO comparison. You don't need to activate it:
`scripts/run_baseline.py` checks which Python it's running under and re-launches itself with
`third_party/baseline-venv`'s Python automatically. `uv run python scripts/run_baseline.py …`,
`python scripts/run_baseline.py …` and the baseline's own python all work.
- Never add `ultralytics` to the main environment (the pre-commit hook also blocks
  `src/` files that import it).
- Never pip-install into either environment by hand. The lock files are the source of truth.
- `uv run` / `uv sync` make `.venv` match `uv.lock` exactly and remove anything extra.
- Windows/AMD: `uv.lock` resolves `torch` from PyPI (fine on the Mac). On the GPU worker,
  `scripts/setup_windows_rocm.ps1` installs everything from the lock *except* torch/torchvision
  and then adds AMD's ROCm wheels. AMD's `rocm` package works out its dependencies on the
  target machine at install time, so it can't go into the shared lock. See "Remote GPU worker".

## Layout
```
LICENSE                Apache-2.0
pyproject.toml, uv.lock  main environment (src/): rfdetr, trackers, supervision>=0.31, polars
src/soccer_analysis/   our own pipeline package (Apache-2.0, allowed-license deps only)
  tables.py            stage file formats (Parquet tables + JSON manifests); numpy+polars only
  video.py             frame reading (OpenCV, BGR) + H.264 writing (ffmpeg pipe)
  detect.py            stage 1: RF-DETR detection (person + sports ball)
  track.py             stage 2: ByteTrack (trackers) on saved person detections
  render.py            stage 3: annotated video from saved files; side_by_side()
  ball.py              ball: most confident per frame (video renderer); track_ball = static/pitch filters + linking
                       (<= 40 m/s), gap filling (<= 3 s), smoothing, in metres (needs a calibration)
  evaluate.py          MOT export + HOTA/MOTA/IDF1 scoring (trackers.eval)
  tiling.py            automatic tiling of very wide frames (>= 2:1) before detection
  stats.py             label-free metrics (persons/frame, ball rate, track fragmentation, ID breaks)
  pitch.py             pitch filter: drop people whose foot point is outside a pitch outline (fixed camera)
  appearance.py        shirt-colour histogram per person box (appearance.parquet), needs the video
  stitch.py            offline track stitching: re-join broken tracks + fill short gaps
  calibration.py       pitch calibration: image pixels -> pitch metres (lens + homography + spline) and back (to_image), fixed camera
  calibrate.py         calibration tool's fitting: clicked landmarks + points on lines -> calibration (lens model, checks)
  landmarks.py         pitch landmarks, clickable lines and line drawing in metres, for any pitch size
  radar.py             radar view: top-down pitch video of positions in metres
  teams.py             team split from shirt colours (no labels): per track and per box (3 s window); keepers
  coach.py             coach numbers: team heatmaps, distance per track (1 s smoothing), reliability flags
  team_report.py       Team report: rule-based coaching notes from the team metrics, checkable claims, verify()
  report_llm.py        optional LLM rewording of the notes (OFF by default; [report] in local.toml; number guard)
  team_metrics.py      ID-free team metrics per frame/second: position, defensive line, width, depth, area, line gaps
  coach_plots.py       coach images (matplotlib): heatmaps.png, shape.png, distance.png
  settings.py          machine-specific settings from configs/local.toml (backend local|remote, device, [remote])
  jobs.py              background jobs with one interface: LocalBackend (this machine) / RemoteBackend (SSH worker)
  job_runner.py        runs one local background job (local twin of scripts/job_runner.ps1)
  web/                 local web app: app.py (FastAPI API, 127.0.0.1 only) + static/ (index, analysis, calibrate, team pages; app.js, calibrate.js, team.js, app.css)
configs/local.example.toml  template for configs/local.toml (gitignored: real host, paths, never_commit words)
configs/pitch/         pitch outlines (JSON polygons, committed): soccertrack-v2/<seq>.json from the dataset's
                       keypoints (scripts/pitch_from_keypoints.py); soccertrack-v2-hand/ = hand-marked (2 clips)
configs/ball-reference/  where each SoccerTrack 4-min clip starts in its half (for the reference ball track)
configs/calib/         pitch calibrations (JSON: image<->metre points + lens), committed: soccertrack-v2/<seq>.json
configs/calib-check/   hand-picked points on an M7 frame for scripts/check_calibration_tool.py
data/calib/            own cameras' calibrations from the web app's tool (gitignored, like videos)
baseline/              pyproject.toml + uv.lock for the separate YOLO baseline environment
scripts/               runnable entry points
  run_pipeline.py      OUR pipeline on a video, stage by stage (main env)
  compare_runs.py      metrics table + side-by-side video from saved run folders (main env)
  evaluate_mot.py      score the pipeline on MOT-labelled clips (SoccerTrack v2), on the GPU worker
  jobs.py              background jobs on the configured backend (local default, or --backend remote)
  web.py               start the local web app: http://127.0.0.1:8765
  team_report.py       team_report.json/.md for an analysis folder; --truth checks notes, --llm rewords
  build_demo.py        static read-only demo site (M7 Team report, clip + radar, charts) -> outputs/demo-site/
  team_metrics.py      team metrics charts (PNG) + CSV/JSON for one tracked run (Mac, seconds); --gt adds a label check
  check_calibration_tool.py  calibration tool vs SoccerTrack's calibrations (hand + simulated clicks) and a simulated camera
  analyse_video.py     one video -> outputs/analyses/<name>/ (detect/colour/track; with a calibration also
                       coach outputs + radar); what the web app runs as a job, on either backend
  remote_job.py        background jobs on the GPU worker: start / status / fetch / list (survive disconnects);
                       `start NAME --wsl -- <script>.py|.sh` runs it in the WSL training distro (wsl_job.sh)
  prepare_detection_data.py  SoccerTrack clips + GT -> COCO tiles for training (refuses the test clips)
  train_detector.py    fine-tune RF-DETR (resumable); train_soccertrack.sh = prep + train, re-runnable
                       (3rd arg RESUME_FROM = continue an earlier run in a new folder)
  score_detector.sh    (WSL) fine-tuned weights: val threshold sweep 0.3-0.8 -> pick -> test once -> copy to D:
  train_and_score.sh   (WSL) train_soccertrack.sh then score_detector.sh, as one background job
  setup_wsl_rocm.sh    (in WSL on the GPU worker) ROCm 7.2.1 + librocdxg + .venv with AMD's Linux torch + train extra
  pitch_from_keypoints.py  SoccerTrack raw/<seq>_keypoints.json (+ lens) -> configs/pitch/ and configs/calib/
  coach_report.py      coach images + tracks.csv + README for one tracked run (Mac, seconds); --gt adds a label check
  evaluate_ball.py     score the ball track vs SoccerTrack's reference ball (val grid / test once); Mac, seconds
  align_ball_reference.py  find each clip's start in its half from the labels (writes configs/ball-reference/)
  render_radar.py      radar (top-down pitch) video from a run's tracks in metres, optionally next to the GT
  extract_appearance.py    appearance stage for cached eval folders (several clips in parallel; GPU worker)
  job_runner.ps1       (on the GPU worker) runs one background job; logs + status.json; keeps the PC awake
  check_gpu.py         quick PyTorch/GPU health check (also a test job)
  remote_run.py        run a short pipeline job on the GPU worker from the Mac (pull, copy video, run, copy back)
  setup_windows_rocm.ps1  (on the GPU worker) build .venv from uv.lock + AMD ROCm torch wheels
  export_yolo_detections.py  YOLO baseline detections -> our stage-file format (baseline env)
  _baseline_env.py     helper: re-launch a script in third_party/baseline-venv
  setup_baseline.sh    clone roboflow/sports (pinned), build third_party/baseline-venv, download models+videos
  run_baseline.py      run their soccer example headless (auto-switches to the baseline env), time it,
                       save H.264 video + timings
  trim_clip.sh         cut a short clip with ffmpeg (frame-accurate re-encode)
demo/                  static demo page template (index.html, demo.js, demo.css, vercel.json) + README (deploy steps)
docs/                  devlog.md, licensing.md, attributions.md (CC BY data credits), eval-results.md,
                       pitch-keypoints.md (research: AGPL-free pitch landmarks), ball-datasets.md (research)
data/                  local inputs (gitignored), e.g. data/clips/2e57b9_0_20s.mp4, 2e57b9_0_4s.mp4
outputs/               pipeline outputs (gitignored): timings.jsonl (Phase 0 baseline),
                       runs/<clip>/<run-name>/ (our stage files), runs/<clip>/comparison.md
third_party/           gitignored, never committed:
  sports/              roboflow/sports clone (never edited)
  baseline-venv/       the YOLO baseline environment
.gitattributes         keeps *.sh and .githooks/* with LF line endings on Windows
.githooks/pre-commit   refuses commits with videos, weights, datasets, files >20 MB,
                       or src/ files that import ultralytics
```

## Hard rules: never commit media or models
- Videos (`*.mp4`, `*.mov`, …), model weights (`*.pt`, `*.onnx`, `*.safetensors`, `*.engine`, …),
  datasets/archives, `data/`, `outputs/` and `third_party/` are all in `.gitignore`.
- A pre-commit hook in `.githooks/` blocks them even with `git add -f`. Each fresh clone must
  enable it once: `git config core.hooksPath .githooks` (`setup_baseline.sh` does this).
- Never copy Roboflow's repo, models, or sample videos into tracked files.

## Licensing rules (decided 2026-11-25: Apache-2.0, "Option B")
Full reasoning is in `docs/licensing.md`.
- **Our own code in `src/` is Apache-2.0.**
- **Allowed dependency licenses: MIT, BSD, Apache-2.0, other OSI-approved permissive licenses
  (ISC, PSF, Zlib, BSL-1.0, CNRI-Python, etc.), plus CC0 and MIT-CMU, and MPL-2.0 (unmodified
  only).** This
  covers libraries (including indirect ones), model weights, and training data. MPL-2.0 is
  allowed only for third-party packages we use as-is, like certifi and tqdm. Never copy or
  modify MPL-licensed files.
- **Not allowed:** copyleft licenses (GPL, AGPL, LGPL), apart from the MPL-2.0 exception
  above. Also not allowed: non-commercial, Roboflow PML-1.0, or unknown licenses. Before
  adding any dependency, check its license and its own dependencies' licenses. If it's not
  clearly in the allowed list, stop and ask the owner.
- **Ultralytics YOLO (AGPL-3.0) and Roboflow's sample models are a learning baseline only.**
  They live in `third_party/` (their own `baseline-venv`), run only via
  `scripts/run_baseline.py`, are **never imported from `src/`**, and are **never shipped**
  (web app, GPU worker, Docker image, release).
- **Enforced by the pre-commit hook:** any staged `src/**/*.py|pyi|ipynb` that imports
  ultralytics (`import`, `from … import`, `importlib.import_module`, `__import__`) is refused.
  Comments and docstrings that merely mention it are allowed.
- **Production detector: RF-DETR**, Apache-2.0 sizes only (Nano–Large; not the PML-1.0 sizes
  such as XL/2XL). **Production tracker: Roboflow's `trackers` package** (Apache-2.0).
- Training data must permit training and releasing the trained weights. **CC BY 4.0 is
  allowed for training data** (decided 2026-11-30), with attribution: add an entry to
  `docs/attributions.md` *before* using the data, and ship that file with any weights trained
  on it. Training data only. Other CC variants (NC, ND, SA) are not allowed without asking.

## Our pipeline (Phase 1): RF-DETR + ByteTrack, in stages
Main environment, `--device mps` on the Mac. Each stage reads the previous stage's saved files,
so later stages can be re-run without re-detecting. **Defaults (decided 2026-11-30): RF-DETR
Medium; thresholds person 0.5, ball 0.3** (`DEFAULT_SIZE`, `OPERATING_THRESHOLD` in `detect.py`).
```bash
uv run python scripts/run_pipeline.py --source data/clips/2e57b9_0_20s.mp4                      # all stages, Medium
uv run python scripts/run_pipeline.py --source data/clips/2e57b9_0_20s.mp4 --size medium --stages track,render
uv run python scripts/export_yolo_detections.py --source data/clips/2e57b9_0_20s.mp4             # YOLO, baseline env
uv run python scripts/run_pipeline.py --source data/clips/2e57b9_0_20s.mp4 --run-name yolo-baseline --stages track,render
uv run python scripts/compare_runs.py outputs/runs/2e57b9_0_20s/{yolo-baseline,rfdetr-nano,rfdetr-medium,rfdetr-large} \
    --side-by-side yolo-baseline rfdetr-medium
```
- Run folder `outputs/runs/<clip>/<run-name>/`: `detect.json` (manifest: video, model,
  thresholds, timing), `frames.parquet` (one row per frame), `detections.parquet` (one row per
  box ≥0.1 conf: frame, x1..y2, confidence, `label` person|ball, `source_class`),
  `track.json` + `tracks.parquet` (frame, track_id, box), `annotated.mp4`.
- **Parquet for tables** (long, typed, compressed, fast to filter with polars, ~3.4M rows for a
  full match); **JSON for manifests** (small, human-readable).
- Detection saves boxes down to **0.1** so ByteTrack's second (low-confidence) matching pass
  can use them. Each detector is judged at its own **operating threshold**: RF-DETR person 0.5 / ball 0.3,
  YOLO 0.25 (confidence scores aren't comparable between models). The tracker uses the same
  value for `track_activation_threshold` / `high_conf_det_threshold`.
- The YOLO baseline comparison: `export_yolo_detections.py` writes YOLO detections in the same
  format (it runs in the baseline env and imports only `soccer_analysis.tables`), and then
  **our** tracker and renderer run on them, so the comparison only differs in the detector.
- **Tiling (automatic):** frames at least 2:1 wide (e.g. 4096×1080 panoramas) are cut into
  overlapping square tiles (side = frame height, ≥20% overlap; 5 tiles for 4096×1080) and detected
  in one batch. Boxes touching inner tile edges are dropped, and duplicates are merged with NMS.
  16:9 video is **not** tiled. `--tiling auto|on|off` (`tiling.py`, recorded in
  `detect.json`). About 2.5× slower per frame. Forcing `on` for 16:9 (2 tiles) found more people
  (22.8 vs 17.6 per frame on the 20 s clip), worth testing on 16:9 match footage later.
- **Tracker choice:** `--tracker bytetrack|ocsort|cbiou|botsort|sort`, `--tracker-args '{"lost_track_buffer": 150, "iou": "giou"}'`
  and `--stitch/--no-stitch` (offline re-joining of broken tracks + gap filling, `stitch.py`), in
  both run_pipeline and evaluate_mot. **Default (decided 2026-12-01): OC-SORT (buffer 150, GIoU)
  + stitching** (chosen on the 8 non-test clips; `TRACKER_DEFAULTS` in track.py). The earlier
  default is `--tracker bytetrack --no-stitch` (reproduces old scores exactly). evaluate_mot run
  names get `-pitch`, `-<tracker>`, `-stitch`, `-colour` suffixes; detections stay cached in the
  base folder `rfdetr-<size>-tiling-<mode>/` and are copied in.
- **Shirt colours (default since 2026-12-01; `--no-colour` to turn off):** `appearance.py` (stage, needs the video; CPU, ~460 fps
  on a 1080p clip on the Mac, 45–99 fps per SoccerTrack clip on the GPU worker) writes
  `appearance.parquet` (28-bin shirt-colour histogram per person box ≥ 0.5). run_pipeline and
  evaluate_mot run it automatically when it's missing; `scripts/extract_appearance.py` does it for eval folders (on
  the GPU worker; all 10 SoccerTrack clips in ~4 min). Stitching then cuts tracks where the colour
  changes (`SPLIT_DIST` 0.4) and only joins tracks with similar colours (`LINK_DIST` 0.6), tuned on
  the 8 non-test clips. Test HOTA 36.3 → 37.8.
- **Long-gap re-joining (default since 2026-12-02):** a second stitching pass joins gaps of
  2–10 s (`LONG_GAP` 250 frames, `LONG_BASE_DIST` 2.0 box heights, colour limit 0.6, no gap
  filling; `"long_gap": 0` in `--stitch-args` turns it off). Test HOTA 37.8 → 39.4.
- **Pitch metres (2026-12-02; `--calib-dir configs/calib/soccertrack-v2` in evaluate_mot,
  `--calib <json>` in run_pipeline):** every track box gets `pitch_x`/`pitch_y` (metres, foot
  point mapped by `calibration.py`), and the tracker is **gated** (`--space gated`, the default
  with a calibration): GIoU minus 0.05 per metre beyond 3 m between predicted and detected foot
  points (`GATE_M`, `GATE_WEIGHT` in track.py). Test HOTA 39.4 → **39.9** (run name `...-gated`).
  Tried and worse: tracking metre boxes (`--space pitch`, best 39.5 vs 42.0 on tuning) and
  re-joining in metres or with a metre veto (`stitch_args` `metres` / `veto_base_m`, off): foot
  points are noisy in depth on the far side (1 px ≈ 0.45 m), worst when partly hidden.
  Radar video: `scripts/render_radar.py --run-dir ... --gt ... --calib ...`.
- **Tried, no gain (2026-12-02), off by default:** hole merging (`hole_max`) and dropping gap-filled
  duplicates (`filled_dup_iou`) in `stitch.py`. Diagnosis: "flicker" is mostly occlusion between
  two *different* players (88% of "covering" tracks are the neighbour's), not one player with two
  tracks. See `docs/eval-results.md`. SoccerTrack appearance files are cached in
  `outputs/eval/soccertrack-v2/rfdetr-medium-tiling-auto/<seq>/` on both machines. Motion-only trackers run on
  saved detections, so tracker experiments run on the Mac in about a minute; `enable_cmc` is off
  (needs frames).
- **Tuning rule:** choose settings on the non-test clips (train + val), then score the test split
  once. Don't pick settings by their test score.
- **Pitch filter (optional, fixed cameras):** `--pitch configs/pitch/<...>.json` (run_pipeline) or
  `--pitch-dir configs/pitch/<dataset>` (evaluate_mot; run name gets `-pitch` and reuses the
  cached detections of the run without it). Before tracking, person boxes whose foot point
  (bottom-centre) is outside the hand-marked outline by more than 0.2 × box height are dropped
  (`pitch.py`). Outlines follow the **outer white lines**, not the grass: grass often extends
  past the lines (benches, logos, practice areas). Moving (handheld) cameras need per-frame outlines (Phase 3).
  **With a calibration (`--calib-dir` / `--calib`, default since 2026-12-02)** the filter works in
  metres and per track (run name `-pitchm`): boxes > 5 m outside the lines are dropped before
  tracking; after stitching, tracks with < 50% of boxes at least 1 m inside the lines are dropped
  (`MARGIN_M`, `TRACK_MARGIN_M`, `TRACK_MIN_FRAC`, `TRACK_STAGE` in pitch.py; `--pitch-filter-args`,
  `{"mode": "outline"}` = old filter). Fixes players getting a new ID after a throw-in/corner, and
  removes assistant referees. Test HOTA 39.9 → 40.3.
- Only persons are tracked. **Ball: at most one per frame**, the most confident box at or above
  the ball threshold (`ball.py`, `best_ball_per_frame`), used by rendering and stats. **Ball
  track (2026-12-04, `ball.track_ball`, needs a calibration):** the pretrained model's ball
  candidates minus static spots (a spare ball off the touchline won 76–97% of frames) and
  off-pitch ones, linked over time with a 40 m/s limit, gaps ≤ 3 s filled. Test (M7 + M9) vs
  SoccerTrack's reconstructed reference ball: within 3 m in 7.1% of frames (old rule 3.7%),
  F1@3m 10.6 (4.8); val 28.8. The detector is the limit (ball ≈ 11 px in a 4096 px panorama).
  Radar: `render_radar.py --ball-det-dir <pretrained run>/<seq> --ball-ref <seq>`. The raw
  `detections.parquet` keeps every candidate. Later: pick the ball using where it was in
  previous frames (motion prediction / a ball tracker) instead of confidence alone.
- The tracking stage first removes near-identical person boxes (class-agnostic NMS,
  IoU > 0.7). YOLO's per-class NMS can output one person as both "player" and "referee"; after
  relabelling to "person" that made the tracker flip IDs (32/500 frames). RF-DETR has no
  such duplicates.
- **Results so far (20 s clip, M2 Air):** RF-DETR Nano / Medium / Large detect at
  22 / 11.7 / 8.3 fps vs YOLO 3.9 fps. Medium tracks as steadily as YOLO (27 vs 28 IDs, 0 vs 1
  probable breaks). Pretrained COCO RF-DETR finds fewer players (19 vs 23 per frame), misses
  the far goalkeeper, also tracks sideline staff, and needed a ball threshold of 0.3 to approach
  YOLO's ball rate (now the default). **Default: RF-DETR Medium**; revisit after fine-tuning on soccer
  classes. Full table: `docs/devlog.md` (2026-11-30) / `outputs/runs/2e57b9_0_20s/comparison.md`.
- RF-DETR weights download to `~/.roboflow/models/` (outside the repo; ~370–420 MB each).
- Benchmarks on the fanless Mac: use ≥300 frames, run detection for each model with a cool-down
  in between, and track/render afterwards (see devlog 2026-11-30).

## Processing backends: local (default) or remote (2026-12-06)
Where processing jobs run is a setting, not code: `[backend] mode` in `configs/local.toml`,
`"local"` (default; this machine, `device = "auto"` = cuda > mps > cpu) or `"remote"` (the SSH
GPU worker in `[remote]`). Both backends have one interface in `src/soccer_analysis/jobs.py`
(`start / status / fetch / list`, `JobStatus`) and the same job folder
`outputs/jobs/NAME/{job.json, status.json, stdout.log, stderr.log}`.
```bash
uv run python scripts/jobs.py start NAME -- scripts/run_pipeline.py --source data/clips/x.mp4   # configured backend
uv run python scripts/jobs.py --backend remote start NAME -- scripts/check_gpu.py              # override
uv run python scripts/jobs.py status NAME        # / fetch NAME / list
```
Local jobs run detached (`python -m soccer_analysis.job_runner`, own session, `caffeinate` on
macOS), so they survive the terminal or web server exiting. `--device` is added for scripts that
take it. `scripts/remote_job.py` stays the remote-only CLI (adds `--wsl`, `--no-pull`).
`run_pipeline.py --device` now defaults to `auto`.

## Local web app (2026-12-06)
`uv run python scripts/web.py` → http://127.0.0.1:8765 (only reachable from this machine; Host
header must be localhost; no accounts, no cloud).
1. Choose a video (uploaded into `data/uploads/`, gitignored) or one already in `data/`.
2. Pick a pitch calibration: own cameras (`data/calib/`, made with the calibration tool below) or
   SoccerTrack's (`configs/calib/...`; auto-picked when the file name contains a clip id like
   128057). Without one, only an annotated video is made: radar/heatmaps/shape/distances need
   pitch metres. Own cameras have no pitch outline file: people off the pitch are dropped with the
   calibration alone (`--pitch-filter-args '{"calib_only": true}'`, track.py).
3. Pick the backend (local / remote worker; the owner's default is remote, 2026-12-06),
   optionally "quick test: first N frames". The home page checks whether the GPU PC is reachable;
   if it's asleep/off it says so in plain words (`jobs.WorkerUnreachable`), refuses remote starts,
   and an analysis page that loses the PC mid-job says so and keeps checking.
The job is `scripts/analyse_video.py` on that backend; remote results (small files) are fetched
back automatically when it finishes. Results page: radar video, team heatmaps, team shape,
distance chart + per-track table with the reliability flags (hatched / ⚠ + reason). Records:
`outputs/web/analyses/<name>.json`; results: `outputs/analyses/<name>/`. The fine-tuned detector
is used when its weights exist on the machine running the job (else the pretrained one, noted).
Tested 2026-12-06 on a 30 s M7 clip on the remote worker (125 s) and the 20 s clip locally.
**Team report (`/analysis/<name>/team`, 2026-12-07):** rule-based coaching notes from the team
metrics (summary per team, the teams compared, situations that lasted 8+ s: deep/high line, big
gaps between lines, stretched/compact, fast shifts), each with ▶ time buttons that jump the
analysed video there (2 s early; `#t=SECONDS` links too), the radar in step beside it. If the video
isn't on this computer the buttons play the radar. Notes are fixed sentences with measured
numbers and a machine-checkable `claim`; no causes or advice. Width/area: averages only, "less
certain". Labelled clips: `team_metrics_truth.csv` in the folder → every note marked holds / not.
Optional LLM rewording: `[report]` in configs/local.toml (off by default, key only via an env var
name); a rewording is kept only with exactly the same numbers/times, the rule text stays visible.
Made by analyse_video.py (step 2) for every calibrated analysis; old analyses need re-running.
`analyse_video.py --reuse-run DIR --register` makes a web analysis from an earlier tracked run
(test: `M7-full-128057`, the 4-min M7 run; its video is only on the PC).
**Open the server only to test, then stop it** (owner, 2026-12-06: no idle resource use).

**Static demo site (2026-12-10, `demo/`):** a read-only page of the M7 Team report for showing
people: 29 s compressed camera clip + full 4-min radar side by side (radar is the clock; the camera
follows while the moment is in the clip, later moments are "radar only"), the charts, the notes
with ▶ buttons and ✓/✗ label checks, SoccerTrack v2 credit (CC BY 4.0, link, paper, changes made).
No backend, no requests (`connect-src 'none'`). `uv run python scripts/build_demo.py` builds
`outputs/demo-site/` (~6 MB; media never in git) with a privacy scan. **Deploying is the owner's
job** (Vercel CLI from that folder; steps in `demo/README.md`); never deploy it ourselves.

**Calibration tool (`/calibrate`, fixed cameras; 2026-12-06):** show a frame of a video, click
known pitch points (corners, penalty-area corners, halfway line, centre circle, goal area, posts;
numbered on a mini pitch) and any number of points along straight lines (touchlines, goal lines,
halfway line, penalty-area lines: useful where there are no landmarks). Scroll to zoom, drag to pan.
It fits after each click (`calibrate.fit`): plain homography, or with 8+ landmarks a **lens model
fitted from the clicks** (OpenCV standard or fisheye model, whichever fits the clicks best in
pixels) + optional spline, chosen by leave-one-out error; draws the fitted pitch lines over the
frame; flags clear outlier clicks. Saved to `data/calib/<name>.json` (+ `.jpg` frame; gitignored),
re-editable (`/calibrate?edit=<name>`), with the clicks stored. Pitch size is an input (outer size;
inner markings full-size); coach plots, team sides and the radar use the calibration's size.
Remote jobs copy `data/` calibrations to the worker (`--calib`/`--pitch` under data/).
Accuracy (`scripts/check_calibration_tool.py`, vs SoccerTrack's own calibration, itself ~0.1-3 m):
hand clicks on M7 (16 landmarks + 11 line points) typical 0.98 m, worst 4.1 m; landmarks only
1.7 m / 6.8 m; simulated ordinary stadium camera 0.4 m / 1.8 m. **Click points along the near
touchline** on wide-angle cameras. Handheld/moving cameras: Phase 3.

## Remote GPU worker (Windows PC, RX 7900 XTX)
- **Reach it:** `ssh <worker>` from the Mac (over Tailscale; the alias in `~/.ssh/config` holds
  the address, user and key; no password). The SSH user is an administrator, so Windows
  OpenSSH reads the key from `C:\ProgramData\ssh\administrators_authorized_keys` (ACL:
  SYSTEM + Administrators only), not from the user's `.ssh` folder. The remote shell is
  **cmd.exe**.
- **Repo:** `<repo>` (clone of GitHub `main`, hooks enabled). Tools: git 2.48,
  uv 0.13.10 (winget), Python 3.12.16 (uv-managed), ffmpeg (winget). Space: ~470 GB free on that drive.
- **Environment:** `<repo>\.venv` = everything in `uv.lock` except
  torch/torchvision, plus AMD's **ROCm 7.2.1** wheels (`torch 2.9.1+rocm7.2.1`,
  `torchvision 0.24.1+rocm7.2.1`, `rocm-sdk-*`). Built by `scripts\setup_windows_rocm.ps1`.
  - **Never run `uv run` or plain `uv sync` on the GPU worker.** They would swap torch back to PyPI's
    (no AMD GPU). Use `.venv\Scripts\python.exe`, and re-run the setup script after
    `uv.lock` / `pyproject.toml` change (`remote_run.py` stops and says so):
    `ssh <worker> "powershell -ExecutionPolicy Bypass -File <repo>\scripts\setup_windows_rocm.ps1"`
  - Driver: Adrenalin **26.11.2** works. AMD's docs ask for 26.2.2 for the 7.2.1 release; newer
    has been fine. Smart App Control is off (AMD says it can interfere with ROCm).
- **Run a job from the Mac:**
  ```bash
  uv run python scripts/remote_run.py --source data/clips/2e57b9_0_20s.mp4            # Medium
  uv run python scripts/remote_run.py --source data/clips/2e57b9_0_20s.mp4 --size large
  ```
  It warns if local code isn't pushed (the PC runs the GitHub version), runs
  `git pull --ff-only` there, copies the video if needed (videos aren't in git; it keeps the
  same path under `data/`), runs `run_pipeline.py --device cuda`, and copies the run folder back
  to `outputs/runs/<clip>/rfdetr-<size>-remote/`.
- **Long jobs: use background jobs** (survive disconnects / Mac sleep):
  ```bash
  uv run python scripts/remote_job.py start NAME -- scripts/<script>.py [args]   # returns at once
  uv run python scripts/remote_job.py status NAME     # state, start/end, last log lines
  uv run python scripts/remote_job.py fetch NAME      # logs + results -> same paths on the Mac
  uv run python scripts/remote_job.py list
  ```
  `start` pulls, copies a `--source` video if needed, adds `--device cuda`, and launches
  `scripts/job_runner.ps1` via **WMI (Win32_Process.Create)**. Windows OpenSSH kills everything
  started inside an SSH session when it closes; WMI-started processes aren't part of the session.
  The job runs as the logged-in user (same home, model weights, HF login), with GPU access verified.
  Logs and `status.json` live in `<repo>\outputs\jobs\NAME\`. The runner keeps
  Windows awake while a job runs (`SetThreadExecutionState`); the power plan's sleep is also
  "never". Options go *before* `--` (e.g. `start NAME --force -- ...` to replace a finished job).
  `remote_run.py` (synchronous, waits for the result) is only for short jobs.
- **Speed (2026-11-30, 20 s clip, detection, batch 1):** Nano 44.4 / **Medium 26.8** / Large
  20.0 fps, about 2.0–2.4× the Mac, with identical detections. Full 90-min match estimate:
  Medium ≈ 84 min of detection (not measured yet).
- **Windows gotchas:**
  - From zsh, wrap remote commands in **single quotes** so backslashes arrive unchanged.
  - `mkdir X 2>nul` failed silently over SSH; use `if not exist X mkdir X`.
  - For PowerShell, send scripts base64-encoded:
    `powershell -NoProfile -EncodedCommand <UTF-16LE base64>`, and set
    `$ProgressPreference='SilentlyContinue'` (otherwise CLIXML progress noise comes back).
  - `scp` paths use forward slashes: `<worker>:C:/path/to/repo/...`.
  - Windows long paths are **off**: keep paths short.
  - Git for Windows converts to CRLF; `.gitattributes` keeps `*.sh` and `.githooks/*` LF.
  - The uv cache and the repo are on different drives, so the setup script sets `UV_LINK_MODE=copy`.

## Evaluation against labelled data (SoccerTrack v2)
- **Data (on the GPU worker only):** `<repo>\data\soccertrack-v2\mot\`. 10 × 4-min
  **panoramic** clips (25 fps; 8 at ~4096×1080, 117092 at 3840×1906, 132831/M9 at 3840×1504) + MOT ground truth (`frame,id,x,y,w,h,-1,...`,
  **0-based frames**, all 22 players incl. goalkeepers, **no ball, no referees**). CC BY 4.0:
  attribution in `docs/attributions.md`. The Hugging Face token is read-only and stored only on
  the GPU worker (`hf auth login`); never ask the owner to paste it into chat.
- **Run from the Mac as a background job** (default run name `rfdetr-medium-tiling-auto`):
  `uv run python scripts/remote_job.py start eval-all -- scripts/evaluate_mot.py --gt-dir data/soccertrack-v2/mot --frame-base 0 --tag all`
  then `... status eval-all` / `... fetch eval-all`. Or on the worker itself:
  `.venv\Scripts\python.exe scripts\evaluate_mot.py --gt-dir data\soccertrack-v2\mot --device cuda --frame-base 0 --tag all`
  Calibration files (`raw/<seq>/*_keypoints.json` etc., small) are in `data/soccertrack-v2/raw/` on
  the GPU worker and the Mac. Current best settings: add `--pitch-dir configs/pitch/soccertrack-v2
  --calib-dir configs/calib/soccertrack-v2`. Official splits: `--sequences 128057,132831 --tag test` (M7+M9, **headline number**),
  `--sequences 117093,132877 --tag val` (M2+M10); the other six are training matches.
  Detections are cached per clip and per tiling mode (`--redetect` to redo); re-scoring takes about
  a minute. Full run: ~43 min untiled, roughly 2.5× longer tiled.
- **Outputs:** `outputs/eval/soccertrack-v2/<run-name>/results-<tag>.json/.md`. **Record every
  result in `docs/eval-results.md`** (committed) and compare on the test split.
- **Baseline (2026-11-30, RF-DETR Medium + ByteTrack): test HOTA 19.3** (DetA 33.8, AssA 11.2,
  MOTA 19.3, IDF1 21.6). Causes: loose boxes from squashing the panorama to 576×576, 127 IDs
  for 22 players, far-side misses. **With automatic tiling: test HOTA 30.1** (MOTA 30.4,
  IDF1 28.4; misses −78%, but false boxes +52%, mostly non-players off the pitch/referees);
  **all 10 clips 18.4 → 29.6**, val 21.5 → 33.8 (2026-12-01), every clip improved.
  **+ pitch filter: test HOTA 33.3, MOTA 59.8** (false boxes halved, 99.3–99.5% of labelled
  players kept). Outlines now come from the dataset's keypoints for all 10 clips (test 33.7).
  **+ OC-SORT + stitching: test HOTA 36.3** (IDF1 37.4, ID switches −60%). ID keeping (AssA ~22)
  is still the weakest part. **+ shirt colours: test 37.8; + long-gap re-joining: test HOTA 39.4**
  (AssA 25.7, IDF1 43.1). **+ pitch calibration, gated tracker: test HOTA 39.9** (AssA 26.3,
  IDF1 44.2; needs `--calib-dir configs/calib/soccertrack-v2`). **+ pitch filter in metres, per
  track: test HOTA 40.3** (MOTA 75.8, IDF1 45.0, false boxes −23%). **+ fine-tuned RF-DETR Medium
  (SoccerTrack train clips, 30 epochs), person threshold 0.7 chosen on val: test HOTA 45.7**
  (DetA 70.1, AssA 30.0, MOTA 85.9, IDF1 51.6, false boxes −49%, misses −40%; **current best**;
  add `--weights <...>/rfdetr-medium-st2/checkpoint_best_total.pth --weights-tag st2
  --person-threshold 0.7`). Validation (M2 + M10): 50.0 → 62.7. **60 epochs (2026-12-04): no gain**
  (val mAP 0.745 → 0.749, but test HOTA 44.5 at its val-chosen threshold 0.8, which loses many
  players on M9); the 30-epoch model stays the default (owner, 2026-12-04). Choosing the threshold on only two
  validation clips is fragile: revisit later. Remaining ID errors are mostly
  swaps between players really close together (often teammates): occlusion, not one player with
  two tracks.
  See `docs/eval-results.md`.
- Scoring library: `trackers.eval` (Apache-2.0, TrackEval port). Always sanity-check new
  datasets: frame base (0 vs 1) and a self-score of 100.
- AMD's docs say ROCm 7.2.1 on Windows has **no ML training support**. Training runs in WSL2
  (next section).

## Training in WSL2 on the GPU worker (set up 2026-12-03)
- Distro `rocm` (Ubuntu 24.04, WSL2, stored on the worker's data drive); the old "Ubuntu" distro is WSL1,
  so don't use it. Shell in: `ssh <worker> 'wsl -d rocm -u root -- bash -l'`. The repo clone
  lives at `/root/soccer-analysis` (WSL's own disk: fast); SoccerTrack data is read through
  `/root/st2-mot` -> `$WIN_REPO/data/soccertrack-v2/mot` (`WIN_REPO` = the Windows clone `<repo>` as
  seen from WSL, `/mnt/<drive>/...`; `remote_job.py --wsl` passes it to `wsl_job.sh`).
- Build or refresh: `wsl -d rocm -u root -- bash -l /root/soccer-analysis/scripts/setup_wsl_rocm.sh`
  (after `uv.lock` changes, git pull there first). **Never `uv sync` / `uv run` in WSL**: it would
  install PyPI's CUDA torch. The Windows GPU driver is **not** changed (26.11.2 works).
- Gotchas:
  - `HSA_ENABLE_DXG_DETECTION=1` and `ROCM_PATH=/opt/rocm-7.2.1` come from
    `/etc/profile.d/rocm-wsl.sh`, so use `bash -l`.
  - `/opt/rocm` is a real folder (made by librocdxg), not ROCm's link: the libraries are in
    `/opt/rocm-7.2.1/lib`.
  - WSL gets 15 GB of RAM by default; training used about 4 GB.
- **Licenses:**
  - `librocdxg` (MIT + one AMD-proprietary binary) is allowed only as machine-side GPU
    plumbing (owner's decision, 2026-12-03).
  - Never ship it, and never add it to the repo or the lock file.
  - The `rfdetr[train]` extra is the optional `train` extra in pyproject (license-checked).
  - Details: `docs/licensing.md`.
- Jobs: `uv run python scripts/remote_job.py start NAME --wsl --no-pull -- scripts/train_soccertrack.sh [NAME] [EPOCHS]`
  (also any `.py`, e.g. evaluate_mot with `--gt-dir /root/st2-mot`). Logs and status go to
  `<repo>\outputs\jobs\NAME\` as usual. Outputs stay in WSL; copy them to
  `$WIN_REPO/...` to fetch. (`--no-pull` skips the Windows-side dependency check, which doesn't
  apply to WSL jobs; `wsl_job.sh` pulls the WSL clone itself.)
- Speed (RF-DETR Medium, 576 px, batch 8): 4.1 batches/s, 8 GB of GPU memory; 30 epochs on
  6,715 tiles took 105 min. Tiled detection in WSL: 7.5 fps.
- Fine-tuned weights: `outputs/train/rfdetr-medium-st2/checkpoint_best_total.pth`, in WSL and
  copied to `<repo>\outputs\train\`. One class, "player": **no ball, no
  referees**, so keep the pretrained model for the ball (owner, 2026-12-03). Trained on CC BY
  data: `docs/attributions.md` ships with the weights.

## Running the Phase 0 baseline
```bash
scripts/setup_baseline.sh                                  # once per machine
scripts/trim_clip.sh third_party/sports/examples/soccer/data/2e57b9_0.mp4 0 20 data/clips/2e57b9_0_20s.mp4
uv run python scripts/run_baseline.py --mode PLAYER_DETECTION --device mps --source data/clips/2e57b9_0_20s.mp4
uv run python scripts/run_baseline.py --mode RADAR            --device mps --source data/clips/2e57b9_0_20s.mp4
```
(The script switches itself to `third_party/baseline-venv`. For a quick check that the
baseline still works, use the 4-second clip `data/clips/2e57b9_0_4s.mp4` (100 frames; RADAR
takes ~3 min on a warm Mac).)
- Modes: `PITCH_DETECTION`, `PLAYER_DETECTION`, `BALL_DETECTION`, `PLAYER_TRACKING`,
  `TEAM_CLASSIFICATION`, `RADAR`. Use `--max-frames N` for quick smoke tests.
- Output goes to `outputs/<clip>-<mode>.mp4`, and a timing record is appended to
  `outputs/timings.jsonl`.
- Use `PYTHONWARNINGS=ignore` to silence supervision's harmless `FutureWarning` spam.
- Why a wrapper instead of their `main.py`: their `main()` calls `cv2.imshow` on every frame
  (opens a preview window, can hang with no screen), prints no timings, and writes the `mp4v`
  codec, which QuickTime won't play. The wrapper imports their `run_*` generators unchanged.

### How the baseline pipeline works (Roboflow `sports` soccer example)
1. **Player detection**: a YOLOv8 model (`football-player-detection.pt`, input 1280 px)
   finds ball/goalkeeper/player/referee boxes in each frame.
2. **Tracking**: ByteTrack links boxes across frames into IDs
   (`minimum_consecutive_frames=3`).
3. **Team classification**: crops of players from every 60th frame → SigLIP image embeddings
   → UMAP (reduce to 3-D) → KMeans (2 clusters = 2 teams). Goalkeepers join the team whose
   centroid is nearest.
4. **Pitch keypoints**: a YOLOv8-pose model finds 32 known pitch landmarks (corners, box
   corners, centre circle…).
5. **Homography** (`ViewTransformer`, `cv2.findHomography`): the visible keypoints are matched
   to their real pitch positions, giving a transform from image pixels to pitch coordinates.
   Each player's foot point (box bottom-centre) is mapped onto a 2D pitch drawing = **radar**.
   This is computed per frame, which is what Phase 3 needs for moving-camera footage.
6. **Ball detection** (separate mode): a separate YOLO model on 640×640 tiles
   (`InferenceSlicer`), because the ball is tiny.

### Known gotchas
- **In the baseline environment, supervision is pinned `>=0.26,<0.28`.** In 0.28+,
  `Detections.merge()` of all-empty detections returns `tracker_id=None`, which crashes
  `RADAR`/`TEAM_CLASSIFICATION` on frame 1 (ByteTrack confirms nothing until frame 3). In 0.31+,
  `sv.ByteTrack` is removed entirely (moved to Roboflow's `trackers` package). That's why the
  baseline has its own environment. The main environment uses supervision ≥0.31.
- `sports` is pinned to commit `21a7d2b` in both `baseline/pyproject.toml` and
  `scripts/setup_baseline.sh`. Keep them in sync.
- Ultralytics respects `.to('mps')` on the model, so `--device mps` does reach the GPU.
- The first `RADAR`/`TEAM_CLASSIFICATION` run downloads SigLIP from Hugging Face (~800 MB,
  cached in `~/.cache/huggingface`).
- **RF-DETR class IDs are COCO category IDs** (1 = person, 37 = sports ball, with gaps up to
  90), not indexes into the 80-name `model.class_names` list. Using that list shifts every
  label (person → "bicycle"). Use `rfdetr.assets.coco_classes.COCO_CLASSES` (dict).
- RF-DETR expects **RGB**; OpenCV frames are **BGR**. Convert before `predict()`.
- Don't run Python from inside `site-packages/rfdetr/`: its `platform/` subfolder shadows the
  standard-library `platform` module and imports crash.

### Baseline speed (M2 Air, MPS, 1080p, 20 s / 500-frame clip)
See `docs/devlog.md` (2026-11-25) for details. **Sustained** (500-frame runs):
player detection **1.69 fps**, radar **0.53 fps**. **Burst** (first ~15–20 s, cool chip):
≈4 fps and ≈1.4 fps. The fanless M2 thermal-throttles after ~15–20 s of GPU load, so
**short smoke tests overstate speed by 2–3×**. Benchmark with ≥300 frames. A 90-minute match
(135k frames) would take ~22 h (detection) or ~70 h (radar) on the Mac, so full matches
belong on the Windows/AMD PC.
- Ultralytics' `NMS time limit … exceeded` warnings during throttling are harmless at batch
  size 1. The timer includes the queued GPU work (MPS is asynchronous), and the frame's
  results are kept before the limit is checked.

## Roadmap (don't start a phase until the owner says so)
- **Phase 0 — Setup + baseline (done 2026-11-25).** uv env, Roboflow soccer example running on
  MPS, timing, licensing research → Apache-2.0, project structure.
- **Phase 1:**
  - ✅ **SoccerTrack v2 terms** (2026-11-30): CC BY 4.0, pseudonymised, cite the paper. The
    Hugging Face gate is "auto" (share contact info) with no extra terms, so training and
    releasing trained weights is allowed with attribution. Recorded in `docs/attributions.md`.
  - ✅ **Build our own baseline in `src/`** (done 2026-11-30): RF-DETR (pretrained COCO) +
    ByteTrack from `trackers`, in stages with Parquet/JSON files, compared to YOLO on the
    20-second clip (table in the devlog). Defaults set: Medium, ball threshold 0.3. Pitch-keypoint options
    researched in `docs/pitch-keypoints.md` (nothing built).
    Possible next steps: filter out non-players (pitch mask / team classification), fine-tune RF-DETR on soccer classes.
  - ✅ **Fine-tuned RF-DETR Medium on SoccerTrack** (2026-12-03, WSL2 on the GPU worker): test HOTA
    40.3 → 45.7. 60 epochs tried 2026-12-04: no test gain (44.5). Possible next: choose the
    person threshold on more clips (cross-validation over training matches), a ball class from
    another dataset, the team's own footage (fixed stadium camera, handheld).
  - ✅ **Ball track** (2026-12-04): scored against SoccerTrack's reference ball (test F1@3m
    4.8 → 10.6), drawn in the M7 radar. **Paused on panoramas until we have the team's own
    footage** (fixed stadium camera / handheld) (owner, 2026-12-04). Ball datasets researched in `docs/ball-datasets.md`: none
    clearly usable yet; ask the owner before using any.
  - ✅ **First coach outputs** (2026-12-04, M7, Mac): team heatmaps, average shape, distance per
    tracked player with reliability flags (`scripts/coach_report.py`, `outputs/coach/<clip>/`).
    Teams are right for 97% of boxes; only 2 of 33 tracks are trustworthy per player (ID swaps).
  - **Priority change (owner, 2026-12-07): team-level product first.** Player-level work (ID
    correction, per-player stats) is on hold. Step 1 ✅ (2026-12-07): ID-free team metrics
    (`scripts/team_metrics.py`, `outputs/team/<clip>/`): position, defensive line, width, depth,
    area, distance between lines, per second, checked against labels on M7. Step 2 ✅ (2026-12-07):
    Team report page (rule-based notes + video moments; optional LLM rewording, off by default).
  - ✅ **Tested on SoccerTrack v2** with an evaluation script (2026-11-30): "before training"
    baseline test HOTA 19.3 (see `docs/eval-results.md`).
  - ✅ **Windows/AMD PC set up as a remote GPU worker** (2026-11-30; see "Remote GPU worker").
    Still to do: time a **full match** there.
- **Phase 2:** Restructure the pipeline into **stages that each save their output to a file**
  (detections → tracks → pitch coordinates → stats). Add team classification, a possession
  estimate, and heatmaps.
- **Phase 3:** Handle **moving-camera (handheld)** footage by mapping each frame onto the pitch
  separately. Build a tool where the coach **confirms player identities** (the system guesses
  jersey numbers, the coach corrects them).
- **Phase 4:** Detect **events** (passes, turnovers, shots), find patterns for each player, and
  generate **LLM coaching tips**. **Every tip must link to the clips that support it.**
- **Phase 5:** **Web app**: uploads, a job queue, a GPU worker, and a results page. ✅ First
  private, local-only version (2026-12-06, FastAPI + plain HTML/JS, local or remote backend).
  Later: frontend framework (license check first), hosting.
- **Phase 6:** **Pilot** with 1–2 real coaches.
