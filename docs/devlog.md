# Devlog

## 2026-11-25: Phase 0: setup and baseline pipeline

### What we set up
- **Tools:** git 2.50, Homebrew 7.0, ffmpeg 9.0 and `gh` were already installed (and `gh` was
  already logged in). Installed **uv 0.13** with Homebrew. The system Python is Apple's 3.9,
  which we leave alone. uv downloaded its own **Python 3.12.13**.
- **Repo:** cloned `SpaceOreo37/soccer-analysis` into the (empty) project folder, keeping the
  existing README and Python `.gitignore`.
- **Environment:** `pyproject.toml` + `uv.lock`, a `.venv` built with `uv sync`. PyTorch 2.15
  with MPS confirmed working. The baseline stack (`sports` pinned to commit `21a7d2b`,
  `ultralytics` 8.4, `gdown`, `supervision` 0.27) lives in a separate `baseline` dependency
  group because Ultralytics is AGPL-3.0.
- **Roboflow `sports`:** cloned into `third_party/sports/` (gitignored). Their `setup.sh`
  downloaded 3 models (~135 MB each) and 5 sample Bundesliga clips (30 s, 1080p, 25 fps each).
  SigLIP (~775 MB) downloads from Hugging Face on first radar run.
- **Our scripts:** `scripts/run_baseline.py` (headless wrapper + timing + H.264 output),
  `scripts/trim_clip.sh` (ffmpeg trim), `scripts/setup_baseline.sh` (one-command setup).
- **Protection against committing media/models:** extended `.gitignore`, plus a pre-commit hook
  (`.githooks/pre-commit`) that refuses videos, weights, datasets and anything >20 MB, even
  with `git add -f`. Tested with a fake `test.pt`, and it was blocked.
- **Docs:** `CLAUDE.md`, `docs/licensing.md`, this devlog.

### What worked
- All six modes of the example run on `--device mps` (pitch, player, ball, tracking, team
  classification, radar).
- Ultralytics really does use the GPU: `.to('mps')` is respected (checked `predictor.device`).
- Output videos re-encoded to H.264 so QuickTime plays them.

### What broke (and fixes)
1. **`AttributeError: module 'supervision' has no attribute 'ByteTrack'`.** uv installed the
   newest supervision (0.32.2). ByteTrack was removed in 0.31 (it moved to Roboflow's
   separate `trackers` package).
2. **After pinning `<0.31`: `TypeError: 'NoneType' object is not iterable` on
   `detections.tracker_id`.** ByteTrack needs 3 consecutive frames before it confirms a track,
   so frames 0–1 have no tracks. From supervision **0.28** on, `Detections.merge()` of
   all-empty detections returns `tracker_id=None` (up to 0.27 it was an empty array). Found
   the exact version by running a tiny test script against 0.23 → 0.30.9 with
   `uv run --with supervision==X`.
   **Fix:** pin `supervision>=0.26,<0.28` (installed 0.27.0.post2). No changes to their code.
3. **Their `main.py` calls `cv2.imshow` every frame.** Avoided by importing their `run_*`
   generators from our wrapper instead.
4. **Speed mystery:** the full runs were 2–3× slower than 15-frame smoke tests. Diagnosed as
   **thermal throttling** of the fanless M2. Speed is ~4.1 fps for the first ~15–20 s, then
   drops to ~0.5 and settles around 1.4–1.8 fps. GPU memory, process memory and swap stayed
   flat (no leak, 47% RAM free). Starting at frame 100 instead of 0 still showed the fast
   burst then a drop, so it's time-under-load, not video content. Ultralytics prints
   `NMS time limit 2.050s exceeded` while throttled. That's harmless at batch size 1: the
   timer includes the asynchronous GPU work, and results are saved before the check.
   (Temperature itself wasn't read; that needs `sudo powermetrics`.)

### Timing numbers
Clip: `data/clips/2e57b9_0_20s.mp4`, the first 20 s of their `2e57b9_0.mp4`
(1920×1080, 25 fps, **500 frames**). MacBook Air M2, MPS, Python 3.12.13, torch 2.15.0.
Runs were back-to-back (player detection first).

| Mode | Total time | Setup | Sustained fps | Slower than real time |
|---|---|---|---|---|
| PLAYER_DETECTION | 297.4 s (~5 min) | 1.3 s | **1.69** | 14.9× |
| RADAR | 955.6 s (~16 min) | 21.2 s | **0.53** | 47.8× |

"Setup" = model loading. For radar it also includes collecting player crops from every 60th
frame and fitting the team classifier (SigLIP → UMAP → KMeans).

Burst speeds (15-frame smoke tests, cool chip, loop fps): pitch 11.1, player detection 3.9,
tracking 3.3, radar 1.4, ball 1.0, team classification 0.45.

**What this means:** a 90-min match = 135,000 frames, which would be ~22 h for detection
alone or ~70 h for radar on this Mac. The Mac is for short clips only. Full matches go to
the RX 7900 XTX.

Speed-up ideas for later (not tried): run the detector on every 2nd–3rd frame and let the
tracker fill gaps, a smaller input than 1280 px, half precision, CoreML/ONNX export, and
running the pitch model less often when the camera is still.

### Outputs
- `outputs/2e57b9_0_20s-player-detection.mp4`
- `outputs/2e57b9_0_20s-radar.mp4`
- `outputs/timings.jsonl` (machine-readable timing records)

### Open decisions for the owner
- **Project license** (see `docs/licensing.md`). The real question is whether to keep
  Ultralytics YOLO (AGPL-3.0) or plan to replace it with Apache-licensed RF-DETR + `trackers`.

## 2026-11-25 (later): License decision: Apache-2.0, detector switch planned

### Decision
- The project is licensed **Apache-2.0** ("Option B" in `docs/licensing.md`). Added `LICENSE`,
  a License section in the README, and `license = "Apache-2.0"` in `pyproject.toml`.
- Everything under `src/` may only use **permissive** licenses (MIT, BSD, Apache-2.0). That
  includes libraries, weights, and training data.
- Ultralytics YOLO (AGPL-3.0) and Roboflow's sample models stay in `third_party/` as a
  **learning baseline only**: never imported from `src/`, never shipped.
- Production detector: **RF-DETR** (Apache-2.0 sizes, Nano–Large). Production tracker:
  Roboflow's **`trackers`** package (Apache-2.0).

### Why
- **We have to retrain on amateur footage anyway.** Roboflow's sample models learned from
  professional Bundesliga broadcasts: a high camera, perfect grass, pro kits, TV framing. Veo
  follow-cam footage of youth and high school games looks different (lower camera, smaller
  fields, mixed kits, lots of zooming). We'd need to train our own detector either way, so
  training an Apache-licensed RF-DETR instead of YOLO costs little extra.
- With YOLO the Phase 5 web app would have been bound by AGPL section 13. Apache-2.0 lets
  anyone (clubs, schools, companies) use and host it with only attribution required, and it
  includes an explicit patent grant that MIT lacks.
- The sample models also have unclear training-data terms (Kaggle DFL competition data).
  Training our own on clearly licensed data removes that question.

### Found while checking
- **Dependency conflict for Phase 1:** `rfdetr` 1.12 needs `supervision>=0.29`, `trackers` 2.7
  needs `>=0.31`, but the YOLO baseline only works with `supervision<0.28` (see the Phase 0
  entry). The two can't share one environment, so the Phase 1 setup must separate them
  (uv conflicting groups, or a separate venv for the baseline). Recorded in CLAUDE.md.
- Direct dependencies of `rfdetr` and `trackers` are all permissive (torch, torchvision,
  transformers, supervision, numpy, scipy, opencv-python, pydantic, requests, rich, tqdm,
  jsonargparse, pyDeprecate). Their own dependencies still need checking when we install them.

No processing was run this session (letting the laptop cool down).

## 2026-11-25 (evening): Two environments + src/ import guard

### What we did
- **Split the environments** to solve the supervision conflict (YOLO example needs `<0.28`;
  `rfdetr` needs `>=0.29`, `trackers` needs `>=0.31`):
  - **Main `.venv`** (for `src/`): dropped the `baseline` dependency group and added `rfdetr`
    1.12.1, `trackers` 2.7.0, `supervision` 0.32.2. `uv sync` removed ultralytics from it
    automatically. Imports of `trackers.ByteTrackTracker` and `RFDETRNano/Small/Medium/Large`
    work. No models downloaded or run yet.
  - **YOLO baseline** now has its own environment in `third_party/baseline-venv/` (gitignored),
    built from a tracked `baseline/pyproject.toml` + `baseline/uv.lock`. Same versions as
    Phase 0: torch 2.15.0, supervision 0.27.0.post2, ultralytics 8.4.219. Building it took
    under a second because uv reused its download cache.
  - Why keep the recipe in git but the environment in `third_party/`: the environment folder is
    a disposable build product (like `.venv/`). The recipe plus lock file are what let the
    Windows PC rebuild the exact same environment.
- `scripts/run_baseline.py` now **re-launches itself with the baseline Python** if started
  from any other environment, so `uv run python scripts/run_baseline.py …` still just works.
  Timing records now include the supervision version.
- `scripts/setup_baseline.sh` builds the baseline environment with `uv sync --project baseline
  --locked` (exact versions from the lock file).
- **Pre-commit guard:** commits are refused if any staged `src/` Python file or notebook imports
  ultralytics.

### Tests
- **Baseline still runs:** RADAR on a new 4-second clip (`data/clips/2e57b9_0_4s.mp4`,
  100 frames), started from the *main* environment via `uv run` to test the auto-switch. It
  completed in 178.8 s (setup 11.0 s, 0.59 fps), and the timing record shows supervision
  0.27.0.post2, so it ran in the baseline environment. Output looks right (teams, IDs, minimap).
  The speed was already the throttled speed from frame 1, so the laptop was still warm from
  earlier.
- **Hook:** a real `git commit` of a fake `src/soccer_analysis/_hook_test.py` containing
  `from ultralytics import YOLO` was refused. Then 13 cases were run through the hook directly:
  8 import styles were all blocked (`import ultralytics`, `import os, ultralytics`,
  `import ultralytics.utils as u`, an indented `from ultralytics…`, `importlib.import_module`,
  `__import__`, and two notebook-cell forms). 5 were correctly allowed (comment, docstring,
  `import ultralytics_compat`, `from trackers import …`, and an ultralytics import in
  `scripts/`, which is outside `src/`). Test files deleted. The weights guard still blocks a fake
  `test.pt`.
- **License audit of the main `.venv`** (61 packages): all permissive except **certifi** and
  **tqdm** (**MPL-2.0**, weak file-level copyleft, pulled in by `requests`/`rfdetr`). Open
  question for the owner.

### Bug found after pushing (and fixed)
- The first run of the updated `setup_baseline.sh` unexpectedly installed packages. Cause:
  the script used a **relative** `UV_PROJECT_ENVIRONMENT=third_party/baseline-venv`, and uv
  resolves that relative to the *project* directory (`baseline/`), not the current folder.
  So it built a second, stray 1.3 GB environment at `baseline/third_party/baseline-venv`, and
  my version check looked at the real one. (It wasn't committed: the `.gitignore` rule
  `third_party/` matches at any depth.) The 4 s radar test was unaffected because it used the
  real `third_party/baseline-venv`.
- **Fix:** the script now passes an absolute path (`pwd -W` on Git Bash for a `C:/…` path,
  else `pwd`). The stray environment was deleted. Re-running setup now just checks the real
  environment ("Checked 82 packages") and creates nothing under `baseline/`. CLAUDE.md and
  the comment in `baseline/pyproject.toml` were corrected too.
- Lesson: when a check passes "for an unclear reason", look for a second copy of the thing
  being checked.

## 2026-11-30: Phase 1 started: our own RF-DETR + ByteTrack pipeline vs the YOLO baseline

### What we built
- **`src/soccer_analysis/`**, built in stages from the start. Each stage saves files into
  `outputs/runs/<clip>/<run-name>/`, and the next stage reads only those files:
  1. `detect.py`: RF-DETR (pretrained COCO, Apache-2.0 sizes only), keeping `person` +
     `sports ball`, saving every box with confidence ≥ 0.1 → `detections.parquet`,
     `frames.parquet`, `detect.json`.
  2. `track.py`: ByteTrack from Roboflow's `trackers` on the saved person boxes →
     `tracks.parquet`, `track.json`.
  3. `render.py`: annotated H.264 video drawn **only from the saved files**; plus
     `side_by_side()`.
  - `tables.py` (file formats), `video.py` (OpenCV reading + ffmpeg H.264 pipe), `stats.py`
    (label-free metrics).
- **Parquet vs JSON:** detections and tracks are long tables (one row per box; a full match
  would be ~3.4M rows). Parquet is columnar, typed and compressed: 500 frames came to
  212–504 KB, and files load in milliseconds with polars. Small run metadata (model,
  thresholds, timing) goes in human-readable JSON manifests.
- **Scripts:** `run_pipeline.py` (run any subset of stages), `compare_runs.py` (table +
  side-by-side), `export_yolo_detections.py` (YOLO baseline detections in our format; runs
  in the baseline environment and imports only `soccer_analysis.tables`), and
  `_baseline_env.py` (shared "re-launch in baseline env" helper, now also used by
  `run_baseline.py`).
- Added `polars` (MIT), plus `numpy` and `opencv-python` as direct dependencies of the main
  env. Declared `polars` in the baseline env too (it was already there via Ultralytics; same
  version).

### Fair-comparison setup
- The YOLO detections go through **our** tracker and renderer, so the comparison only
  differs in the detector.
- Each detector runs at its own default threshold (YOLO 0.25, RF-DETR 0.5; confidence scores
  aren't comparable between models), and the tracker uses the same value.
- Detection only, one model at a time, a 3-minute cool-down before each RF-DETR size;
  tracking and rendering afterwards.

### Results: `data/clips/2e57b9_0_20s.mp4` (500 frames, 1080p), M2 Air, MPS

| Metric | YOLO baseline | RF-DETR Nano | RF-DETR Medium | RF-DETR Large |
|---|---|---|---|---|
| Input size (px) | 1280 | 384 | 576 | 704 |
| Detection speed, burst / sustained (fps) | 3.9 / 3.9 | 21.9 / 22.2 | 12.1 / 11.7 | 8.3 / 8.3 |
| Persons per frame (mean, min–max) | 23.1 (22–25) | 16.1 (11–20) | 19.2 (13–22) | 19.5 (14–23) |
| Frames with ball, at threshold | 76.4% | 19.2% | 38.6% | 40.2% |
| Frames with ball, conf ≥ 0.3 | 72.8% | 33.2% | 67.4% | 74.6% |
| Frames with 2+ balls (false positives) | 3.6% | 0% | 0% | 0% |
| Unique track IDs | 28 | 33 | 27 | 29 |
| Active tracks per frame | 23.0 | 22.0 | 22.2 | 22.7 |
| IDs per active track (lower = steadier) | 1.22 | 1.50 | 1.21 | 1.28 |
| Tracks lasting ≥ 90% of clip | 21 | 15 | 20 | 19 |
| Probable ID breaks (estimated) | 1 | 4 | 0 | 0 |

Tracking: < 1 s per run; rendering: ~7 s per run (CPU + ffmpeg).

**Eyeballed** (side-by-side frames 100 / 275 / 450):
- RF-DETR (COCO "person") also tracks **non-players**: sideline staff and people near the bench.
- It **missed the far goalkeeper** at frame 450.
- It misses the ball more often at 0.5 (e.g. frame 275).
- YOLO, which was fine-tuned on soccer, finds players, goalkeeper and ball more reliably, but
  is 3× slower than Medium.
- No ID *swaps* were seen in the sampled frames. Swaps can't be measured without labels.

**What it means:**
- **Speed:** RF-DETR is 2–5.7× faster than YOLO on the Mac, mostly because of the smaller
  input image.
- **Players:** pretrained-COCO RF-DETR misses 4–7 players per frame at 0.5. ByteTrack makes
  up for much of that by keeping tracks alive with low-confidence boxes (22 active tracks for
  every RF-DETR size).
- **Ball:** RF-DETR's ball scores are low. A per-class ball threshold of ~0.3
  (`rfdetr.ClassThresholds`) brings Medium/Large close to YOLO's ball rate.
- **Recommendation: RF-DETR Medium** for now. It's 3× faster than YOLO, has the steadiest
  tracks (0 breaks, IDs per track equal to YOLO), and finds nearly as many persons as Large.
  Large adds a little ball recall for ~30% less speed; Nano misses too many players.
  Fine-tuning on soccer classes (player / goalkeeper / referee / ball) is what will fix the
  goalkeeper misses and the non-player detections, and the size choice should be revisited
  then (Large may be affordable on the RX 7900 XTX).

### What broke (and fixes)
1. **Wrong labels from RF-DETR** ("bicycle", "surfboard", "tv" on a soccer pitch). The model
   outputs **COCO category IDs** (1 = person, 37 = sports ball, with gaps up to 90), but
   `model.class_names` is the 80-name list without gaps, so the lookup shifted every label.
   Fixed by mapping through `rfdetr.assets.coco_classes.COCO_CLASSES`.
2. **`AttributeError: partially initialized module 'platform'`** when running a Python
   one-liner from inside `site-packages/rfdetr/`: its `platform/` subfolder shadowed the
   standard-library `platform` module. Run from the repo root.
3. **YOLO looked worse at tracking than it is (my bug).** At first YOLO had 37 IDs and 5
   probable breaks. Three of those breaks had a 1-frame gap and 1.5–8 px of movement, i.e. the
   same standing person getting a new ID. Cause: YOLO runs NMS separately per class, so one
   person sometimes came out as both "player" and "referee" (19 times) or "goalkeeper" and
   "player" (13 times), in 32/500 frames. Once both were relabelled "person", the tracker
   flipped between two IDs. RF-DETR had 0 such duplicates (DETR-style set prediction).
   **Fix:** the tracking stage now removes near-identical person boxes (IoU > 0.7,
   class-agnostic NMS) before tracking, for every detector. Only tracking + rendering had to be
   re-run (seconds, no GPU), which is the point of the staged design. After the fix: YOLO 28
   IDs and 1 break.
   (`persons per frame` for YOLO is still counted before de-duplication, which inflates its
   mean by ~0.06.)

### Thermal note
- No throttling was visible this time: all four runs had the same burst and sustained speed.
- YOLO held **3.9 fps** for all 500 frames (129 s), while Phase 0's PLAYER_DETECTION run
  dropped to 1.69 fps sustained.
- Differences: Phase 0 also drew boxes and wrote video inside the same loop (extra CPU heat
  and work), and today each run started after a cool-down.
- Possibly room temperature too. The cause isn't proven, so Phase 0's sustained numbers
  shouldn't be compared directly with today's.

### Pitch keypoints (research only)
See `docs/pitch-keypoints.md`.
- Short version: license-clean options exist. RF-DETR's own Apache-2.0 keypoint model
  (`RFDETRKeypointPreview`, already in rfdetr 1.12.1), RF-DETR-Seg line segmentation,
  MMPose/HRNet, and classical OpenCV line fitting + frame-to-frame homography propagation.
- Most published soccer-calibration models are GPL or trained on data without a usable
  license.
- **Veo doesn't let coaches download the panoramic view**, only follow-cam.
- SoccerTrack v2 has calibration data, but it's **CC BY 4.0, which isn't on our allowed
  list yet**.

### Open decisions for the owner
- Allow **CC BY 4.0** for training data (needed for SoccerTrack v2)?
- Use a **lower ball threshold (~0.3)** for RF-DETR in the pipeline defaults?

## 2026-11-30 (later): Decisions: CC BY 4.0 data, ball threshold, default size, summary style

- **CC BY 4.0 allowed for training data**, with attribution.
  - New `docs/attributions.md` is where credits go: an entry must be added *before* a CC BY
    dataset is used, and the file ships with any weights trained on it (trained weights count
    as adapted material).
  - It has a "planned" entry for SoccerTrack v2. Its extra Hugging Face download terms still
    need reading.
  - Scope: training data only. NC/ND/SA Creative Commons variants are still not allowed.
  - Rules updated in `licensing.md` (rule 5), `CLAUDE.md` and `pitch-keypoints.md`.
- **RF-DETR ball threshold 0.3** (person stays 0.5): `OPERATING_THRESHOLD` in `detect.py` is now
  per class.
  - In the 2026-11-30 benchmark, Medium found the ball in 39% of frames at 0.5 vs 67% at 0.3,
    ~~with no double-ball frames~~. **Correction (2026-11-30, later):** that was only true at
    0.5. At 0.3, Medium has a second (false) ball in 9.2% of frames (Large 7.6%, YOLO 1.8%).
  - Detection still saves everything ≥ 0.1. The threshold is only the operating point used by
    tracking, rendering and stats.
  - `compare_runs.py` now shows person and ball thresholds as separate rows.
  - The four existing benchmark run folders keep their original 0.5 in `detect.json` (they
    record what was actually run).
- **Default model size: Medium.** It already was the default; now it's an explicit, commented
  `DEFAULT_SIZE` used by both `detect.py` and `scripts/run_pipeline.py`.
- Smoke test (30 frames, no `--size`): ran RF-DETR Medium, manifest shows
  `{"person": 0.5, "ball": 0.3}`, ball found in 53% of those frames. Test folder deleted.
- **Summary style rule** added to CLAUDE.md: short, plain language, decisions first, about 8
  bullets max, technical details in the devlog.

## 2026-11-30 (evening): Windows/AMD PC set up as a remote GPU worker

### Setup
- **SSH:** key-based login already worked (`~/.ssh/config` alias for the PC → `<user>@<Tailscale IP>`,
  key `~/.ssh/id_ed25519`). Verified the Windows admin rule: the SSH user is in Administrators, so
  the key lives in `C:\ProgramData\ssh\administrators_authorized_keys`. Its ACL is
  SYSTEM + Administrators only, which OpenSSH requires. Remote shell: cmd.exe.
- **Inventory:**
  - Windows 11 Pro 26H2 (build 26300), RX 7900 XTX with Adrenalin 26.11.2 (Windows driver
    32.0.32029.2010), plus the CPU's built-in Radeon graphics.
  - 31 GB RAM; free space C: 79 GB, D: 473 GB, E: 638 GB.
  - git 2.48 and ffmpeg present; Python 3.11/3.13 but no 3.12; no uv; long paths off.
- **Installed:** uv 0.13.10 (winget, user scope), Python 3.12.16 (uv-managed). Repo cloned to
  `<repo>` (a short path because long paths are off, on the drive with the space).
- **AMD PyTorch:** AMD's docs (Radeon/Ryzen, Windows) list **ROCm 7.2.1 + PyTorch 2.9.1, Python
  3.12 only**, RX 7900 XTX (gfx1100) supported, and say "the 26.2.2 graphics driver must be
  installed". `repo.radeon.com/rocm/windows/` has nothing newer than 7.2.1. The PC's newer
  26.11.2 driver **worked**, so no driver change was needed. Smart App Control is off and
  Application Guard isn't installed (AMD says both can interfere).
- **Why not just `uv sync`:** AMD's torch wheel requires `rocm[libraries]==7.2.1`, a source
  package whose `setup.py` works out its dependencies on the target machine at install time
  ("intended to be built implicitly on a target machine"). That can't go into a lock file built
  on the Mac. Read via HTTP range requests on the wheel metadata (no 800 MB download) plus the
  sdist's files (not executed).
- **Solution:** `scripts/setup_windows_rocm.ps1` runs
  `uv sync --locked --inexact --no-install-package torch --no-install-package torchvision`,
  then `uv pip install`s AMD's 7.2.1 SDK + torch + torchvision wheels (~2.5 GB, 3.5 min). Jobs
  use `.venv\Scripts\python.exe` and never `uv run`. Verified: `torch 2.9.1+rocm7.2.1`, HIP
  7.2.53211, `cuda.is_available() == True`, **device 0 = AMD Radeon RX 7900 XTX** (the
  integrated GPU isn't listed), `uv pip check`: all 69 packages compatible.
- **`scripts/remote_run.py`** (Mac side): warns about unpushed code, `git pull --ff-only` on the
  PC (stops if `uv.lock`/`pyproject.toml` changed), copies the video if missing, runs
  `run_pipeline.py --device cuda`, copies the run folder back as
  `outputs/runs/<clip>/rfdetr-<size>-<worker>/`.
- Added `.gitattributes` so `*.sh` and `.githooks/*` keep LF line endings on Windows.

### Benchmark: same 20 s clip (500 frames, 1080p), detection fps, sustained

| Size | Mac M2 (MPS) | PC RX 7900 XTX (ROCm) | Speed-up |
|---|---|---|---|
| Nano (384 px) | 22.2 | 44.4 | 2.0× |
| Medium (576 px) | 11.7 | 26.8 | 2.3× |
| Large (704 px) | 8.3 | 20.0 | 2.4× |

- Same results on both machines: persons per frame identical (16.1 / 19.2 / 19.5), ball rate
  at 0.3 within 0.6 points, unique IDs within 1. The PC runs used the new 0.3 ball threshold;
  the Mac runs were recorded at 0.5 (the "at ≥0.3" column compares like with like).
- One-time setup on the first run of each size: 37 s (Nano), 18 s (Large), mostly the weights
  download (to `%USERPROFILE%\.roboflow\models`). Medium (already downloaded by the smoke
  test) set up in 2.5 s.
- Tracking 0.7 s and rendering ~4 s per 500 frames on the PC.
- **Full-match estimate** (90 min = 135,000 frames), detection only, batch size 1, no
  optimisation: Nano ≈ 51 min, **Medium ≈ 84 min**, Large ≈ 1 h 53 min. Rendering would add
  ~18 min. Not measured yet (Phase 1 task). Possible speed-ups later: batching frames,
  half precision, `optimize_for_inference()`.

### What broke (and fixes)
1. A combined cmd command with `mkdir D:\dev 2>nul & ...` failed with "The system cannot find
   the path specified". `if not exist X mkdir X` works. Cause not pinned down. Documented in
   CLAUDE.md.
2. PowerShell over SSH printed CLIXML progress noise. Fixed with
   `$ProgressPreference='SilentlyContinue'`; scripts are sent base64-encoded
   (`-EncodedCommand`) to avoid quoting problems.
3. `remote_run.py` first tried to create `.` instead of `data\clips`. I took the parent of a
   *Windows* path string with the Mac's path class, where `\` is an ordinary character.
   Fixed by taking the parent of the POSIX path first.
4. **Correction to the previous entry:** at ball threshold 0.3, RF-DETR Medium has a second
   (false) ball in **9.2%** of frames (Large 7.6%, YOLO 1.8%). The earlier "no double-ball
   frames" was only true at 0.5. Possible fix: keep only the most confident ball per frame.
   Owner decision.

## 2026-11-30 (late): One ball per frame

- **Decision:** keep only the **most confident ball per frame** (there's only one ball on the
  pitch). New `src/soccer_analysis/ball.py` → `best_ball_per_frame(detections, threshold)`, used
  by the render stage. `detections.parquet` still keeps every candidate (≥ 0.1), so nothing has
  to be re-detected to change the rule.
- **Check on real data** (PC Medium run, ball ≥ 0.3): 383 ball boxes in 334 frames became 334
  boxes, max 1 per frame. The kept box is always the most confident, and no frame lost its ball.
- Stats: "frames with ball" is unchanged by the rule. The old "frames with 2+ balls" is renamed
  "frames with 2+ ball candidates, before top-1 rule", a diagnostic of raw detector output.
  Medium at 0.3: 9.2%; YOLO at 0.25: 3.6%.
- Re-rendered all 7 runs (CPU only, ~8 s each). New side-by-side with the current defaults:
  `outputs/runs/2e57b9_0_20s/side_by_side_yolo-baseline_vs_rfdetr-medium-<worker>.mp4`.
- Example, frame 148: two candidates (0.51 and 0.42), only the 0.51 one is drawn. From one
  frame you can't tell which is the real ball.
- **Smarter fix for later:** use **where the ball was in previous frames**. Predict its next
  position from recent motion and pick the candidate closest to that (or use a dedicated ball
  tracker). That would handle cases where a false "ball" scores higher than the real one, and
  bridge frames where the real ball isn't detected at all.

## 2026-11-30 (night): First accuracy numbers on labelled data (SoccerTrack v2)

### Data
- The owner created a **read-only** Hugging Face token and entered it on the GPU PC themselves
  (`hf auth login` over `ssh -t`). It's stored only on the PC; we only checked `hf auth whoami`.
- Read the dataset card + `mot/README.md` first and recorded the terms in
  `docs/attributions.md` **before** downloading the data: CC BY 4.0, pseudonymised, cite the
  paper.
- Downloaded only `mot/` (21 files, 3.59 GB, ~7 min) to
  `<repo>\data\soccertrack-v2\mot\`.
- **What's labelled:**
  - 10 four-minute clips (≈6,000 frames, 4096×1080, 25 fps) from a **fixed panoramic camera**
    (not follow-cam).
  - MOT text format `frame,id,x,y,w,h,-1,-1,-1,-1`, **0-based frames**.
  - **All 22 players incl. goalkeepers in every frame**, each with a persistent ID.
  - **No ball, no referees.**

### Evaluation code
- `src/soccer_analysis/evaluate.py`: tracks → MOT files (configurable first frame), MOT
  reader/writer, scoring with `trackers.eval` (Apache-2.0, adapted from TrackEval; already a
  dependency).
- `scripts/evaluate_mot.py`: per clip, detection (cached) → tracking → MOT file, then
  HOTA / CLEAR (MOTA) / Identity (IDF1).
  - Ground truth is cut to the processed frames, and empty class/conf columns are treated as
    scored.
  - Result sets are named with `--tag` (all / test / val).
- Plain-language metric explanations are in `evaluate.py` and `docs/eval-results.md`.
- Sanity checks:
  - our tracks scored against themselves = 100 / 100 / 100, 0 ID switches;
  - shifting by one frame drops HOTA to 79.7;
  - on SoccerTrack, frame base 0 scored higher than 1 (HOTA 50.2 vs 48.4 on 300 frames),
    matching the README.

### Baseline "before training" (RF-DETR Medium + ByteTrack, on the GPU PC)

| Split | HOTA | DetA | AssA | MOTA | IDF1 | ID switches |
|---|---|---|---|---|---|---|
| **Test (M7 + M9)** | **19.3** | 33.8 | 11.2 | 19.3 | 21.6 | 1,557 |
| Validation (M2 + M10) | 21.5 | 31.7 | 14.9 | 9.6 | 23.8 | 1,524 |
| All 10 clips | 18.4 | 30.7 | 11.3 | 7.3 | 19.3 | 9,142 |

- Speed: 59,842 frames in 43 min = **23.4 fps** on 4096×1080 (estimate was 75 min; the
  smoke test's fps included model loading).
- A 300-frame smoke test had scored HOTA 50.2. The full clips score much lower, so I checked
  for an evaluation bug before trusting the numbers.
  - **No sync drift:** the best frame offset was 0 across the whole clip.
  - The drop is real, with three causes:
    1. **loose boxes** from squashing the 4096-wide panorama into 576×576: boxes are 32% too
       wide, and only 57% of players reach 50% overlap although 81% are found;
    2. **broken tracks**: 127 IDs for 22 players;
    3. **far-side players missed.**
  - Details in `docs/eval-results.md`.

### Ideas for improving the score (not done; owner decides)
- **Tile the panorama** (e.g. 2–4 tiles at the natural aspect ratio) or run RF-DETR at a
  non-square input size: no training needed, and should fix the loose boxes and far-side
  misses.
- **Better tracking:** longer `lost_track_buffer`, or an appearance-based tracker (BoT-SORT /
  re-ID in `trackers`) to cut the 127 → 22 ID fragmentation.
- **Fine-tune RF-DETR** on the 6 training matches. Note: AMD's docs list **"No ML training
  support" on Windows** for ROCm 7.2.1, so training would need another setup (e.g. Linux on
  the PC, or a cloud GPU).

### What broke
- Two remote commands failed because of quoting (a PowerShell one-liner, and a loop with
  `\\` inside double quotes). Re-done with base64 `-EncodedCommand` / single quotes, as already
  documented in CLAUDE.md.

## 2026-11-30 (late night): Automatic tiling + disconnect-proof background jobs

### Tiling (`src/soccer_analysis/tiling.py`)
- Frames at least **2:1** wide are tiled automatically; 16:9 (Veo follow-cam, 1.78) is not.
  `--tiling auto|on|off` in `run_pipeline.py` / `evaluate_mot.py`, recorded in `detect.json`.
- Square tiles (side = frame height), evenly spaced with ≥ 20% overlap: 4096×1080 → **5 tiles
  of 1080×1080, 326 px overlap**. All tiles go to RF-DETR in one batch.
- Merging: boxes touching an *inner* tile edge are dropped (the overlap is wider than any
  player, so that player is complete in the neighbouring tile), then per-class NMS (IoU 0.5)
  removes duplicates. Our own code + supervision's NMS (MIT), so license-clean.
- `evaluate_mot.py` re-detects when the cached detections used a different tiling mode, and
  names runs `rfdetr-<size>-tiling-<mode>` by default, so the untiled baseline folder isn't
  overwritten.
- Mac check: forced tiling on the 16:9 clip (2 tiles) found 22.8 persons/frame vs 17.6 untiled
  (YOLO: 23.1), at 7.3 vs 12.6 fps. Worth trying on real Veo footage later.

### Background jobs on the GPU PC (`scripts/remote_job.py` + `scripts/job_runner.ps1`)
- Windows OpenSSH kills everything started inside an SSH session when it closes. `start` instead
  launches the runner through **WMI (`Win32_Process.Create`)**, so the job is outside the
  session, runs as the logged-in user, and writes `outputs/jobs/<name>/{job.json, status.json, stdout.log,
  stderr.log}` on the PC.
- `status` shows state, times, exit code and the log tail, and flags "stopped unexpectedly" if
  the process vanished. `fetch` copies logs plus results (automatic for `evaluate_mot.py` and
  `run_pipeline.py`). `list` shows all jobs.
- Tested:
  - a 40 s GPU check job kept running after the starting SSH connection closed;
  - it saw the RX 7900 XTX and computed on it, with the right user and home folder;
  - it finished with exit code 0.
- **Keep-awake:** the runner calls `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED)`;
  `powercfg /requests` showed it while a job ran. The PC's power plan sleep is also "never".
- Bugs fixed while testing:
  - the generated PowerShell had `$$true` instead of `$true`;
  - `argparse.REMAINDER` swallowed options placed before `--`, so the command line is now
    split at `--` manually.
- The Mac has no automatic notification for PC jobs, so I polled `status` once a minute from a
  background loop.

### Quick score: 2 test clips with tiling (vs baseline)
- **Test HOTA 19.3 → 30.1**, MOTA 19.3 → 30.4, IDF1 21.6 → 28.4. Missed players 106k → 24k
  (−78%), false boxes 104k → 158k (+52%). Full table in `docs/eval-results.md`.
- 300-frame check first (M7): HOTA 50.9 → 78.4 with tiling.
- False boxes, diagnosed on M9: only 7% are loose boxes on real players. 54% are below all
  labelled players (near touchline/benches), 43% at pitch height (referees, linesmen, people
  beside the pitch), 3% in the far stands. **Next fix: keep only people on the pitch.**
- Speed: 8.3 fps tiled (5 tiles/frame) vs 23.4 untiled.

### Not done tonight (on purpose)
- The full 10-clip tiled evaluation. The owner starts it in the morning:
  `uv run python scripts/remote_job.py start eval-all -- scripts/evaluate_mot.py --gt-dir data/soccertrack-v2/mot --frame-base 0 --tag all`.
  It reuses tonight's cached tiled detections for the 2 test clips, so ~8 clips ≈ 1 h 40 min.

## 2026-12-01: Full tiled evaluation (all 10 SoccerTrack v2 clips)

- The PC was off in the morning (Tailscale "last seen 13 h ago"); it came online in the
  afternoon and I started `eval-all` as a background job at 15:41 (PC time). It finished at
  17:32, exit code 0. The 8 new clips took ~14 min each (~7.1 fps tiled); the 2 test clips
  reused cached detections. Background jobs worked as designed: no babysitting needed.
- **All 10 clips: HOTA 18.4 → 29.6**, MOTA 7.3 → 20.3, IDF1 19.3 → 27.4, misses 596k → 113k,
  false boxes 616k → 930k, ID switches 9.1k → 6.7k, players mostly tracked 30 → 197 of 220.
  Every clip improved. Per-clip table in `docs/eval-results.md`.
- The harmless stderr warning "Model is not optimized for inference" appears once per clip
  (RF-DETR suggests building an optimized inference predictor; might speed detection up, untested).
- Next: keep only people on the pitch (false boxes are now 8× the misses).

## 2026-12-01 (evening): Validation re-score + pitch filter

### Validation split with tiling
- Re-scored M2 + M10 from cached detections (background job, 41 s): **HOTA 21.5 → 33.8**,
  IDF1 23.8 → 31.5, misses 106k → 12k, but false boxes 130k → 244k (MOTA 9.6 → 2.3).

### Clip resolutions (correction)
- Not every clip is 4096×1080: 117092 is 3840×1906 and 132831 (M9) is 3840×1504 (132877 is
  4096×1084). Those two get 3 larger tiles instead of 5, so less zoom, and they're the two
  hardest clips. Idea for later: cap the tile size (e.g. ≤ 1080 px, two rows) for tall frames.

### Pitch filter (`src/soccer_analysis/pitch.py`, `configs/pitch/soccertrack-v2/`)
- Looked at frames first. A "green = pitch" mask won't work: the grass runs well past the
  lines, and people stand on it (coach on the touchline, benches, kids in a practice area with
  its own white lines), plus huge white logos on the grass ("University of Tsukuba") would fool
  an automatic white-line finder. So for a **fixed camera** the outline is hand-marked once
  along the outer white lines (like calibrating the camera): 19–23 points per clip, checked by
  drawing it over frames from different minutes. Only the 2 test clips have outlines so far.
- Rule: keep a person if their foot point is inside, or outside by ≤ 0.2 × box height
  (min 4 px; scales with distance; allows throw-ins). Margin picked before scoring, not tuned.
  Filtering happens before ByteTrack, so off-pitch people never become tracks.
- `evaluate_mot.py --pitch-dir` reuses the cached detections (`--detections-from`), so trying
  the filter is tracking + scoring only: **17 s on the Mac** for both test clips. Checked the
  Mac reproduces the PC's tiled score exactly (30.094).
- **Test: HOTA 30.1 → 33.3, MOTA 30.4 → 59.8, IDF1 28.4 → 32.3; false boxes 158k → 80k**,
  misses 23.6k → 24.7k. M9 gains most (HOTA 26.6 → 32.1, MOTA 0.9 → 57.8); M7 barely changes
  (its false boxes are mostly on the pitch).
- Labelled players kept: 99.3% (M7), 99.5% (M9). Lost ones: a corner kick at the corner flag,
  throw-ins, a stretch on M9's far touchline.
- Remaining weak spot: **ID keeping (AssA 20, ~700 ID switches per clip)**. Remaining false
  boxes are referees on the pitch, loose/duplicate boxes, and people right on the lines.

## 2026-12-01 (late): Pitch outlines from keypoints + fewer ID switches

### Pitch outlines from SoccerTrack's annotated keypoints
- Listed `raw/` on Hugging Face (from the GPU PC, which has the read-only login). Per clip it has
  small calibration files plus big ones (44 MB distortion maps, 318 MB tracker XML). Downloaded
  only `*_keypoints.json`, `*_homography.npy`, `*_camera_intrinsics.npz`, `*_padding_info.csv`:
  **160 KB for all 10 clips**. Didn't load the `.npz` (it needs pickle, which can run code;
  not needed anyway).
- `keypoints.json` maps pitch metres → clip pixels: "(0,68)": [105, 599]. 54 of the 65 points
  lie on the outer lines (every 5.5 m along the touchlines), so the curved outline can be traced
  directly: no homography or lens model needed. `scripts/pitch_from_keypoints.py` writes
  `configs/pitch/soccertrack-v2/<seq>.json` for all 10 clips; checked visually on the night clip
  (117092) and 132877.
- vs my hand outlines: IoU 96.7% / 97.4%, median gap 5–7 px; biggest gap = my mistake at M7's
  far-right corner. Test with keypoint outlines: HOTA 33.3 → **33.7**.

### ID switches
- `track.py` can now use any motion-only tracker from `trackers` (`--tracker`, `--tracker-args`)
  and an offline **stitching** step (`--stitch`, new `stitch.py`). Default unchanged
  (ByteTrack; verified the old score 33.667 and the 20 s clip's 27 IDs are reproduced).
- Tuning rule: choose on the 8 non-test clips, score test once (the 2 validation clips alone are
  both 4096-wide, so they couldn't show that M9's taller frame behaves differently).
- Findings: a longer ByteTrack memory doesn't help, so IDs aren't lost by players vanishing
  for a while; they get mixed up when players are close. **OC-SORT** (observation-centric,
  better through occlusions) is best: tuning HOTA 34.6 → 37.4, ID switches −36%. It ignores
  detections < 0.5 (no ByteTrack-style low-confidence pass), so misses rise; 0.4 ties on HOTA.
- **Stitching:** link a track's end to a later track's start (≤ 50 frames later, within
  0.5 + 1.5/s box heights of the predicted position, similar box height; Hungarian matching),
  then linearly fill gaps ≤ 25 frames. Tuning HOTA 37.4 → 38.9.
- **Test (once): HOTA 33.7 → 36.3**, IDF1 32.2 → 37.4, ID switches 1,421 → 567, MOTA 64.6 →
  73.5. Both clips improve (M7 35.7 → 39.6, M9 31.5 → 32.5).
- Still ~80/164 IDs for 22 players. Diagnosis (validation): ~2/3 of ID changes are swaps, 1/3
  breaks. Next step for swaps: appearance features (team colour histograms, or a permissively
  licensed re-ID model), computed on the GPU PC where the videos are.

## 2026-12-01 (night): New default tracker + shirt-colour matching (in progress)

- **Default is now OC-SORT (buffer 150, GIoU) + stitching** (owner's decision). `--tracker
  bytetrack --no-stitch` reproduces the old default exactly (test 33.667, 20 s clip 27 IDs);
  the new default reproduces 36.270. Eval run names now include the tracker variant, and
  detections are always cached in the base folder, so tracker variants never re-detect.
- **Appearance stage** (`appearance.py`): for each person box ≥ 0.5 confidence, the shirt area
  (rows 15–55%, middle half), minus grass-green pixels, as a 28-bin HSV histogram (12 hues × 2
  saturations + 4 grey levels). Compared with the Bhattacharyya distance. On the 20 s clip:
  460 fps on the Mac, and k-means on the histograms cleanly separates the two teams and the
  referee (checked on a frame).
- **Use in stitching** (`--colour`): split a track where the mean colour of the 10 boxes before
  vs after a frame differs by > 0.35 (a swap), and only join tracks whose end/start colours are
  within 0.30. 97% of track boxes find their colour (matched on frame + exact box). Thresholds
  are first guesses: to be tuned on the 8 non-test clips.
- GPU PC job (owner OK'd): all 10 clips in **4 min 20 s** (estimate was 3–10 min), 4 clips in
  parallel at 45–99 fps each; 61 MB of histograms copied to the Mac.
- **Tuning on the 8 non-test clips** (base 38.9): the first-guess thresholds made it *worse*
  (36.9): the colour gate (0.30) was too strict, refusing true joins (the same shirt looks
  different in sun/shade and poses). Cutting alone helped (40.1). Best region: cut 0.35–0.40,
  gate 0.55–0.60, flat at ~41.2; chose **cut 0.40, gate 0.60 → 41.3**.
- **Test (once): HOTA 36.3 → 37.8**, AssA 21.8 → 23.5, IDF1 37.4 → 39.1, ID switches 567 → 541.
  Both clips improve (M7 39.6 → 41.4, M9 32.5 → 33.6).
- `--colour` is an option, not the default (it needs the video for the appearance stage);
  run_pipeline runs the appearance stage automatically when `--colour` is given.
- Limits: colour can't separate **teammates**; 84 / 176 IDs remain for 22 players. Next ideas:
  stitch across longer gaps with team colour as the main constraint, a permissively licensed
  re-ID model (per-player appearance), or jersey numbers (Phase 3).

## 2026-12-02: Colour matching on by default + long-gap re-joining

- **Shirt colours are now on by default** (owner's decision). evaluate_mot computes the
  appearance stage itself when it's missing (like run_pipeline). The default reproduces test
  37.752; `--tracker bytetrack --no-stitch` still reproduces 33.667.
- **Diagnosis before building:** on the 8 tuning clips, 90% of the remaining ID changes happen
  while the old track is still running (51% swaps to another labelled player, 29% flicker
  between two tracks on one player). Only ~8% are gaps longer than 2 s, so long-gap re-joining
  can fix at most a small share of ID changes, but each fix joins long pieces, which helps
  IDF1/AssA.
- **`stitch.py` refactor:** link finding is now a helper used by two passes. The second pass
  covers gaps of 51..`long_gap` frames with its own distance limit, end speed trusted for 1 s
  only, colour limit 0.6, no gap filling. With the pass off, results are identical (37.752).
- **Tuning (8 clips, base 41.27):** 125 frames 41.54, **250: 41.90**, 375: 41.71, 500: 41.54; speed
  slack and colour limit barely matter; base distance 2.0 gave 41.97 → chosen (250 frames, 2.0).
- **Test (once): HOTA 37.8 → 39.4**, IDF1 39.1 → 43.1, AssA 23.5 → 25.7, ID switches 541 → 492;
  track IDs 84 → 49 (M7) and 176 → 72 (M9) for 22 players. Mac only, no PC time.
- Smoke test: default run_pipeline on the 20 s clip (appearance → track → render) works: 30 IDs.
- **Test split progress (all permissive, no training yet):** 19.3 → 30.1 (tiling) → 33.7 (pitch
  filter) → 36.3 (OC-SORT + stitching) → 37.8 (shirt colours) → **39.4** (long-gap re-joining).
- Next ideas for swaps/flicker: merge two tracks that take turns on one player (overlap-aware
  stitching), per-player appearance (a permissively licensed re-ID model), or jersey numbers.

## 2026-12-02 (later): Flicker: diagnosed, merge fixes built, no gain

- Owner asked to fix flicker by merging tracks that keep trading the same player. Diagnosed
  first with the labels (8 tuning clips, 915 flicker events):
  - 60%: two labelled players overlapping; IDs exchange for ~2 frames and switch back
    (box-matching ambiguity during occlusion). Merging would glue two players together.
  - 19%: duplicate track on one player: in **100%** of these, one box is **gap-filled**
    (stitching invented it while another track really had the player).
  - 20%: the player's track pauses ~1 s and another track covers it, but that track is the
    neighbouring player's long track 88% of the time (only 1% is a short piece in the gap).
- Built both possible fixes anyway (off by default):
  - **hole merge** (short track inside another's gap, lining up at both ends + colour);
  - **drop gap-filled boxes** that overlap another track's real box.
  With both off, results are identical (39.408).
- Tuning: duplicate dropping hurts (41.97 → 41.91; it creates gaps, ID switches 2,112 → 2,738);
  hole merge 41.970 → 41.973 (≈20 merges in 8 clips). **Test once (hole ≤ 250): 39.408 → 39.413.**
  Defaults unchanged. Mac only.
- Lesson: most remaining ID errors happen **during occlusions between two different players**.
  Next options: a permissively licensed re-ID model (tells individuals apart, incl. teammates),
  or tracking in pitch coordinates (metres) via the homography, so crossing paths are judged in
  real distances.

## 2026-12-02 (evening): Tracking with pitch metres + radar video

- Owner asked to map players onto the real pitch with SoccerTrack's calibration, use real
  distances in the tracker and re-joining, tune on the 8 clips, score the test clips once, and
  render a radar video. Mac only.
- **Calibration (`calibration.py`, new):** SoccerTrack's own homography (pitch → undistorted
  image) is 1.6–4.7 m off at their keypoints (median), and a homography alone can't follow the
  stitched panorama, so we fit our own: fisheye undistortion (their lens model) → homography →
  thin-plate spline on the leftover error.
  Leave-one-out on interior keypoints: 0.1–3 m (up to 5.4 m on 117092). Configs
  `configs/calib/soccertrack-v2/<seq>.json` (keypoints + lens; `pitch_from_keypoints.py` writes
  them). Track boxes now get `pitch_x`/`pitch_y` (metres) when a calibration is given.
- **Tracking boxes in metres failed:** 32.8 → at best 39.5 vs 42.0 (8 tuning clips). Changing the
  units (px per metre) did nothing, so it isn't the Kalman tuning; the image box's shape carries
  information, and far-side foot points are noisy in depth (1 px ≈ 0.45 m).
- **What worked: "gated" tracker.** Keep image boxes, but subtract 0.05 from the GIoU for every
  metre beyond 3 m between predicted and detected foot points (custom similarity passed to
  OC-SORT). Tuning 41.97 → 42.41 (6 of 8 clips up). Default when a calibration is given.
- **Re-joining in metres lost** (40.7–41.6 vs 42.4), also as a "veto" on top of box heights.
  Track ends happen during occlusion, where foot points are worst. Kept in box heights.
- **Test (once): HOTA 39.4 → 39.9**, IDF1 43.1 → 44.2, ID switches 492 → 485. M7 up
  (42.2 → 43.4), M9 slightly down (36.2 → 35.9).
- **Radar video (`radar.py`, `scripts/render_radar.py`, new):** top-down pitch, dots coloured
  and labelled by track ID with 1 s trails, ours next to the labelled players. M7, 30 s,
  rendered in ~10 s.
- Without a calibration everything is unchanged (tuning 41.970 reproduced).
- Next: the gain is small because most swaps are between players really close together
  (25% of overlapping pairs are within ~1.3 m). A re-ID appearance model is the bigger lever;
  the calibration is reusable for Phase 2 stats (distance covered, heatmaps).

## 2026-12-02 (night): Research: where to fine-tune RF-DETR (no installs)

- **AMD docs (ROCm 7.2.1, read today):** the RX 7900 XTX is listed for **WSL2** (Ubuntu 22.04/24.04,
  driver "Adrenalin 26.1.1 for WSL2", PyTorch 2.9.1 "official production support") and for
  **native Linux** (Ubuntu 22.04.5/24.04.4, same PyTorch). Neither page says "training" or
  "inference only"; the Windows page says "the entire ROCm stack is not yet supported on
  Windows". AMD's limitations page is gone (404). Community reports on WSL2 are mixed.
- **RF-DETR 1.12.1 training** uses PyTorch Lightning and a pure-PyTorch deformable-attention
  fallback (no CUDA-only kernel required), so ROCm should work in principle; untested. The
  `rfdetr[train]` extra adds ~12 packages (e.g. hotcoco, vernier, ultrafast-pycocotools,
  torch-hungarian) whose licenses must be checked before installing.
- **Cloud (aggregator prices, Dec 2026):** RTX 4090 ~$0.34–0.74/h (RunPod community/secure,
  Vast.ai ~$0.27–0.37), A100 ~$0.44–1.39/h. Rough job size: 6 training clips at 1 frame/s ×
  5 tiles ≈ 7k images, 20 epochs ≈ several GPU-hours → roughly $5–15 per run.
- **SoccerTrack v2 terms:** CC BY 4.0 (dataset card + GitHub LICENSE-DATA: "Both permit
  commercial use"); training and releasing weights allowed with credit, license link, a note of
  changes, and the paper citation (arXiv:2508.01802). The Challenge 2025 page has participation
  rules only, no data restrictions. Unread anonymously: the HF gate text (recorded 2026-11-30 as
  "auto", no extra terms) and `mot/README.md` (401).
- Recommendation: time-boxed WSL2 smoke test first, cloud RTX 4090 as the fallback, no dual boot
  for now.

## 2026-12-02 (late night): Pitch filter in metres, per track

- Owner spotted in the M7 radar that players stepping off the pitch (throw-ins, corners) came
  back with a new ID. Cause: the per-box image filter dropped their boxes, breaking the track.
  Labelled players are outside the lines in 0.5–1.5% of boxes (up to ~5 m); the old filter dropped
  0.1–0.7% of labelled boxes.
- **New filter (pitch.py, track.py; default with a calibration):** drop boxes > 5 m outside the
  lines before tracking; after stitching, drop tracks with < 50% of boxes at least 1 m *inside*
  the lines. First try (tracks "mostly within 1 m outside") was slightly worse (42.17 vs 42.41):
  assistant referees on the touchline got through (+8.7k false boxes). Requiring "inside by 1 m"
  fixed it: 43.08, and 43.15 with the track check after stitching.
- `outside_lines_m` is now a signed distance (negative inside). `--pitch-filter-args` in
  evaluate_mot / run_pipeline; `{"mode": "outline"}` reproduces the old result (42.405).
  evaluate_mot names the run `-pitchm`.
- **Test (once): HOTA 39.9 → 40.3**, MOTA 73.6 → 75.8, IDF1 44.2 → 45.0, false boxes 21.1k → 16.2k;
  track IDs M7 47 → 38, M9 71 → 56. Labelled players outside the lines that we track: M7 33% →
  60%, M9 14% → 45%. Both test clips improved.
- Re-rendered the M7 radar (`...-pitchm-.../128057/radar.mp4`): 23 on screen (22 + referee).
  Mac only; the GPU PC not touched.

## 2026-12-03: Fine-tuned RF-DETR on SoccerTrack (WSL2 on the GPU PC): test HOTA 40.3 → 45.7

The owner was at the PC, and I worked in checkpoints.

**1. WSL2 + ROCm.**
- The existing "Ubuntu" distro is WSL1 (no GPU), so I left it alone and added a new Ubuntu
  24.04 WSL2 distro, `rocm`, at `D:\wsl\rocm`.
- The Windows driver is unchanged (Adrenalin 26.11.2; AMD lists 26.1.1 / 26.2.2) and works.
- Pieces, all in `scripts/setup_wsl_rocm.sh` (one command, re-runnable):
  - AMD's WSL bridge, `librocdxg` 1.2.2, checksum-pinned.
  - The ROCm 7.2.1 runtime libraries from AMD's apt repo.
  - AMD's Linux torch 2.9.1 / torchvision 0.24.0 / triton 3.5.1 wheels, plus everything else
    from `uv.lock`.
- Gotchas:
  - AMD's "lw" torch wheels need the system ROCm libraries.
  - The bridge package creates a real `/opt/rocm` folder, so ROCm's usual `/opt/rocm` link
    can't be made. Fix: point the loader at `/opt/rocm-7.2.1/lib` and set `ROCM_PATH`.
  - `HSA_ENABLE_DXG_DETECTION=1` is needed (ROCm < 7.13).
  - On Linux, `uv.lock` would pull PyPI's CUDA torch and NVIDIA packages, so they're
    excluded by name.
  - My first filter (`^torch`) also dropped torchmetrics. It now matches exact names.
- Result: torch sees the RX 7900 XTX (23.9 GiB), and a matmul works.

**2. Licenses.**
- The owner allowed `librocdxg`: MIT except one AMD-proprietary binary, treated like the
  GPU driver. It's machine-side only.
- ROCm packages: MIT / BSD / NCSA / Apache. SuiteSparse (LGPL parts) is kept out with
  `--no-install-recommends`; hipSOLVER doesn't link it. `pciutils` (GPL) is a command-line
  tool, like git.
- The `rfdetr[train]` extra adds 31 packages, all permissive. It's now an optional extra:
  `uv sync --extra train`.
- Full list in `docs/licensing.md`.

**3. Tiny test.**
- Setup: 3 epochs, 300 tiles. Loss 8.5 → 6.6; validation mAP 0.32 → 0.49. No crashes.
- Speed: about 4.1 batches/s at batch 8 (33 tiles/s), using 7.9 GB of GPU memory.
- The first epoch includes about 40 s of kernel compiling.
- Tiled detection in WSL: 7.5 fps, the same as on Windows.

**4–5. The real run (owner OK'd the plan: 30 epochs; keep the pretrained model for the ball later).**
- New scripts:
  - `prepare_detection_data.py`: same tiles as inference, refuses the test clips.
  - `train_detector.py` and `train_soccertrack.sh`: resumable.
  - `remote_job.py start --wsl` and `wsl_job.sh`: background jobs in WSL via WMI, so they
    survive disconnects.
  - `--weights` / `--weights-tag` (detection with a fine-tuned checkpoint),
    `--person-threshold`, `--colour-min-conf`.
- Data prep: 6,715 train tiles and 1,200 validation tiles in 155 s (4.4 GB, in WSL's disk).
- Training: 105 min.
  - Validation mAP50 was already 0.98 after epoch 0.
  - mAP50-95 rose 0.70 → 0.745: tighter boxes, which is what we needed.
  - The best checkpoint was the last epoch, still creeping up, so more epochs might help a
    little.
- Threshold re-chosen on the validation clips: pretrained 50.0 → fine-tuned 58.8 at 0.5 →
  **62.7 at 0.7** (chosen).
- **Test (once): HOTA 40.3 → 45.7**, MOTA 75.8 → 85.9, IDF1 45.0 → 51.6. False boxes
  16.2k → 8.2k, misses 47.0k → 28.3k, ID switches 484 → 398.
  - M7: 43.9 → 47.9. M9: 36.1 → 43.3.
  - Tables in `docs/eval-results.md`.

**Notes**
- The fine-tuned model detects players only (no ball, no referees). Agreed: use the
  pretrained model for the ball later.
- Weights: in WSL (`/root/soccer-analysis/outputs/train/rfdetr-medium-st2/`), with a copy at
  `<repo>\outputs\train\rfdetr-medium-st2\`. Never committed. They're trained
  on CC BY data, so `docs/attributions.md` ships with them.
- I also refreshed the GPU PC's Windows environment for the new lock (typer 0.29.2 → 0.25.1,
  pulled in by the train extra's version limits).

## 2026-12-03 (evening): Project moved to ~/Coding-Projects

- The owner moved the repo from `~/Downloads/Coding-Projects/` to `~/Coding-Projects/`.
- **What broke:** both Mac venvs. uv venvs store absolute paths: the activate scripts, and the
  editable-install `.pth` that makes `soccer_analysis` importable from `src/`.
- **Rebuilt from the lock files:**
  - `.venv`: `uv sync`.
  - `third_party/baseline-venv`: `UV_PROJECT_ENVIRONMENT="$PWD/third_party/baseline-venv"
    uv sync --project baseline --locked`.
- **Smoke tests passed:**
  - Our pipeline: 20 frames, all stages, MPS.
  - The YOLO baseline: 10 frames.
- **No tracked file had an old path**, including scripts and CLAUDE.md. Scripts find the repo
  from their own location (`REPO_ROOT`). Old run folders under `outputs/` still mention the old
  path in their JSON manifests, but only as a record; no code reads those paths back.
- **GPU PC:** `remote_job.py` list / status / fetch / start all work from the new location,
  and a test job (`check_gpu.py`) passed on the RX 7900 XTX. No training job was running; the
  WSL distro and the trained weights were not touched.

## 2026-12-04: Longer fine-tune (60 epochs): no test gain, 30-epoch model stays the best

- **What ran:** one background job on the GPU PC (`train-e60`, WSL), started 07:05 PC time,
  done 09:44. It ran without the Mac (the owner was away, on a network where Tailscale mostly can't
  connect).
  1. **Resume:** training continued from the 30-epoch run's `last.ckpt` to epoch 60, in a new
     folder `outputs/train/rfdetr-medium-st2-e60` (the 30-epoch folder is untouched). Same
     data, split and settings. RF-DETR's "step" schedule keeps the learning rate at 1e-4 until
     epoch 100, so this trains like one straight 60-epoch run. 30 extra epochs: 110 min, 8.1 GB.
  2. **Best checkpoint on validation mAP (M2 + M10):** epoch 53, mAP50-95 **0.749** (was 0.745
     at epoch 29). Small gain; it improved at epochs 42, 44–46 and 53, then stopped.
  3. **Person threshold re-chosen on validation** (same sweep 0.3–0.8): 0.8 won (HOTA 63.1).
  4. **Test once:** HOTA **44.5** vs 45.7 for the 30-epoch model. Worse.
- **Why worse:** at threshold 0.8 the model misses many players on M9 (misses 41k on M9 alone;
  M9 HOTA 43.3 → 36.1), while M7 improved (47.9 → 51.7). M9 is the 3840×1504 clip; the
  validation clips are 4096×1080 and don't show this. The validation curve was also jumpy
  (58.5 at 0.7, then 63.1 at 0.8), so the choice of threshold is not very stable with only
  two validation clips.
- **Decision (owner, 2026-12-04): keep the 30-epoch model as the default** and the headline
  (test HOTA 45.7). The 60-epoch model's validation gain (63.1 vs 62.7) is within
  noise. We don't re-tune the 60-epoch threshold using test numbers; that would be picking
  settings by the test score.
- **Known weakness, revisit later (owner, 2026-12-04):** choosing the person threshold on only
  two validation clips is fragile. The validation curve jumps around between thresholds, and the
  two validation clips share one camera size (4096×1080), so they say nothing about clips like M9.
- **Lesson:** a better detector (mAP 0.745 → 0.749) doesn't guarantee better tracking. The
  person threshold matters more, and two validation clips aren't enough to choose it reliably.
  Possible next: choose the threshold with more clips (e.g. hold out training matches in turn,
  "cross-validation"), or make tracking less sensitive to it.
- **New scripts:** `score_detector.sh NAME TAG` (validation sweep → pick → test once → copy to
  `D:`), `train_and_score.sh` (train, then score, as one job), and
  `train_soccertrack.sh NAME EPOCHS RESUME_FROM` (resumes into a new folder).
- **Fixed:** `remote_job.py status` crashed on a non-UTF-8 byte in the training log; it now
  replaces such bytes.
- **Backups on the Mac (gitignored):**
  - `outputs/train/rfdetr-medium-st2/checkpoint_best_total.pth`: 30 epochs, 133,803,035 bytes
    (128 MB), sha256 `3a22cb16…6fb546`.
  - `outputs/train/rfdetr-medium-st2-e60/checkpoint_best_total.pth`: epoch 53, 133,803,163
    bytes (128 MB), sha256 `5d98bd0c…283b64`. Next to it: `metrics.csv`, `score_summary.json`.
  - The first automatic copy failed: scp timed out on a restricted Wi-Fi network. I copied the files again
    once the connection worked.

## 2026-12-04 (afternoon): First coach-facing outputs (M7, Mac only)

- **Goal:** the first things a coach would look at, from the current best pipeline on test clip
  M7 (128057): (1) a heatmap per team, (2) each team's average shape, (3) distance covered per
  tracked player, with a note on which numbers to distrust because of ID swaps.
- **Where it ran:** on the Mac, in seconds, from saved files. I copied M7's (and, for choosing
  settings, M2's and M10's) detection, shirt-colour and track files from WSL on the GPU PC, about
  11 MB per clip. Re-tracking M7 on the Mac from the saved detections reproduced the GPU PC's
  result exactly (HOTA 47.878, same 123,293 boxes; positions differ by < 0.0001 m).
- **New code:**
  - `teams.py`: splits players into two teams by shirt colour, with no labels. It looks for the
    two shirt colours shared by the most tracks. Odd shirts are the goalkeepers (one per half)
    or "unknown".
  - `coach.py`: heatmaps, distance per track, and the reliability flags.
  - `coach_plots.py`: the images (matplotlib).
  - `scripts/coach_report.py`: runs everything for one clip.
  - `evaluate.match_to_gt`: pairs each of our boxes with a labelled player, for checking only.
  - matplotlib is now a declared dependency. It was already installed through supervision, so
    the lock gets no new packages, but `uv.lock` changed. Before the next GPU PC job, re-run
    the Windows setup script (remote_job will ask).
- **Choices, made on the training/validation clips (not on M7):**
  - **Distance:** positions are smoothed over 1 s, then summed in 0.2 s steps. Without smoothing,
    the labelled players on training clip 118575 "ran" about 1,240 m in 4 min; with it, about
    510 m (127 m/min), which is realistic. Longer smoothing keeps shaving off 5–10%, so the
    method is about ±10%.
  - **Team per box, not per track:** each box's team comes from the track's shirt colour
    averaged over 3 s. Validation: right team for 93% / 97.5% of outfield boxes (M2 / M10),
    against 81% / 89% when a whole track gets one team. Many long tracks swap between players
    of different teams for minutes.
  - **Reliability flags:**
    - on screen < 50% of the clip;
    - shirt says the other team > 10% of the time;
    - > 10 close calls (< 1.5 m) with teammates.
    On validation, 15 of 18 long tracks that pass are really one player (≥ 90% of the time).
    None of the flagged long tracks on M2 is clean, and 1 of 8 on M10.
  - **One fix after looking at M7, checked on validation:** the goalkeeper pick preferred the
    longest odd-shirt track. On M7, that was a mixed track (61% keeper). It now prefers
    clearly odd shirts. Validation results are identical.
- **M7 results** (images in `outputs/coach/128057/`, gitignored):
  - Teams: white (defends right) and blue (defends left). Right team for **97%** of outfield
    boxes.
  - **Only 2 of 33 tracks (≥ 30 s) pass all checks.**
    - #117: 99.9% one player, 381 m in 3.4 min.
    - #10: passes but is really only 57% one player. It's a same-shirt swap with 8 close
      calls, just under the limit.
  - The short "split" tracks are mostly clean (≥ 96% one player): their numbers are right, but
    each is only part of a player's match.
  - **Honest summary:** the team heatmaps are trustworthy. Per-player distances and average
    positions mostly aren't yet, because tracks mix players. That's the same weakness as AssA
    30 / IDF1 52 in the scores.
- **Next:** better ID keeping is what unlocks per-player numbers (e.g. jersey numbers, or a
  coach confirming identities, Phase 3). An "average shape" relative to the team's centre each
  moment would be less blurred by play moving end to end.

## 2026-12-04 (evening): The ball: track it, score it against SoccerTrack's reference

- **Goal:** the ball from the **pretrained** RF-DETR (our fine-tuned model is players only), at
  most one per frame, tracked over time (smoothing, short gaps filled, impossible jumps
  rejected). Score it against SoccerTrack's ball track: tune on val, score test once. Then draw
  it in the M7 radar.
- **Data:** I re-checked the dataset card: `ball/` is CC BY 4.0 like the rest. I downloaded only
  the 8 half files for M2, M10, M7 and M9 (about 1 MB, revision v1.2). This ran on the GPU PC
  because the access token lives there: about 1 minute, no GPU. The files are copied to the Mac
  under `data/soccertrack-v2/ball/` (gitignored). `docs/attributions.md` is updated.
- **Catch 1: the reference isn't measured.** The card says the ball track is reconstructed from
  annotated events (passes, shots…) in straight constant-speed lines between them, and clamped
  to the pitch in M9 and M10. So "found" means our ball is within 3 m of it (5 m also shown).
  Read the scores as comparisons, not as perfect truth.
- **Catch 2: which minutes?** The 4-minute clips' place in the 45-minute halves isn't
  documented. `scripts/align_ball_reference.py` finds it using only the labels: at the right
  offset, the reference ball is usually at a labelled player's feet.
  - M2, M7 and M9 are the first 4 minutes of the first half (start 5–8 frames before the half
    video). M10 starts 6 minutes in (frame 8,986).
  - The match is clear: median distance 2.5–3.3 m, against 4.4–6.2 m anywhere else.
  - Saved in `configs/ball-reference/soccertrack-v2.json`.
- **Catch 3: a ball that never moves.** The pretrained model reports 15–23 "balls" per frame,
  and its most confident one is a stationary object just off the near touchline in 76–97% of
  frames. So the old rule (most confident ≥ 0.3) finds the ball (within 3 m) in only 0.8% (M2)
  and 6.9% (M10) of frames.
- **New ball track** (`ball.track_ball`, works in metres):
  1. candidates ≥ 0.45 confidence, at most 3 m outside the lines;
  2. drop "static" spots (a "ball" in the same 20-px cell in > 10% of a 60-s block's frames);
  3. the most confident remaining candidate per frame;
  4. link into pieces when reaching the next detection needs ≤ 40 m/s and the gap is ≤ 3 s;
     drop pieces with < 10 detections;
  5. fill gaps inside pieces in straight lines, and smooth over 5 frames.
  The settings were tuned on val (M2 + M10) by F1@3m over 216 + 64 combinations, with the best
  inside the searched range.
- **Results** (found@3m = share of frames with our ball within 3 m of the reference):

  | | Val F1@3m | Val found@3m | **Test F1@3m** | **Test found@3m** | Test found@5m |
  |---|---|---|---|---|---|
  | Old rule (most confident ≥ 0.3) | 3.8 | 3.8% | 4.8 | 3.7% | 8.5% |
  | **Ball track** | 28.8 | 23.6% | **10.6** | **7.1%** | 14.4% |

  - Test is much worse than val. M9 (the 3840×1504 camera) is the worst: we show a ball in only
    23% of its frames, and only 22% of those are right.
  - The detector is the limit: on val, a candidate ≥ 0.45 is within 3 m in only 9–11% of
    frames. Gap filling about doubles that.
- **Radar:** `outputs/coach/128057/radar-ball.mp4` (full 4 min). Ours is on the left with the
  ball as a white dot (hollow = filled in) and a yellow trail; the labels and the reference ball
  are on the right. The ball is shown in 44% of M7's frames (61% of those are filled in).
- **Not done / next:**
  - The pretrained model sees the ball (about 11 px wide in a 4096-px panorama) too rarely. A
    ball class needs training data with real ball boxes: SoccerTrack's ball is only a
    reconstruction, so it isn't good enough to train on.
  - Choosing among *all* candidates using motion (not just the most confident) could recover
    more of the 19–25% of frames where some candidate is near the ball.
  - In production the ball needs a second detector pass (pretrained model) next to the
    fine-tuned player model: about 2× detection time.
- **PC:** the download (above), and the Windows setup script re-run after this commit (`uv.lock`
  changed last session for matplotlib).

## 2026-12-04 (late): Ball work paused on panoramas; ball dataset research

- **Decision (owner, 2026-12-04): ball work on panoramas is paused until we have follow-cam
  (Veo) footage.** On the earlier 20-second broadcast clip (`2e57b9_0_20s`, 1080p, 2026-11-30
  benchmark), the pretrained RF-DETR reported a ball (≥ 0.3) in **67% (Medium) / 75% (Large)**
  of frames.
  - Not verified: that clip has no ball labels.
  - At 0.3, Medium also had a second, false ball in 9.2% of frames.
  On SoccerTrack's panoramas the ball is about 11 px wide and found within 3 m in only 7% of
  test frames (see above). The ball track code (`ball.track_ball`, scoring, radar) stays in
  place for later.
- **Ball dataset research** (no downloads): `docs/ball-datasets.md`.
  - **Nothing is clearly usable yet.**
  - Two CC BY 4.0 candidates need their footage source checked: PBDet-Soccer (Zenodo) and
    martinjolif/football-ball-detection (Hugging Face, broadcast-like).
  - Many "CC BY 4.0" Roboflow sets are frames from Bundesliga TV broadcasts (the Kaggle DFL
    videos), so they're unclear.
  - Out: SoccerNet (NDA), SoccerSum (NC-ND), SoccerDB (NC-SA), OpenSportsBall (custom
    terms), Dryad (NC-ND), infactory-ai (NC).
  - Panoramic sets (SoccerTrack v1, TeamTrack) have no clear dataset license.
  - Cleanest long-term option: label the ball on our own Veo footage, with consent.

## 2026-12-06: Privacy + configurability audit (before the web app)

**Audit (repo + all 55 commits of history), searched for tokens/keys, IPs, host and user names,
home paths, emails:**
- **No secrets anywhere:** no tokens, private keys or passwords, and no IP addresses (the
  Tailscale address was always written as `<tailscale IP>`). The Hugging Face token was never in
  the repo.
- **Personal / machine-specific details found** (current files *and* history):
  - the GPU PC's host name (~125 lines);
  - its Windows user name (6 lines) and one home-folder path;
  - its repo and WSL paths (~10);
  - two remarks about where the owner was;
  - one line saying the owner is a student.
  - **Every commit's author email is the owner's personal address** (git metadata, already
    public on GitHub).
- **Now:** all of these are scrubbed from the current files; the hook's full scan
  (`.githooks/pre-commit --all`) reports nothing in 92 tracked files. **History still contains
  them:** rewriting it needs a force-push and the owner's OK (asked, not done).

**Changes:**
- **Local settings file:** `configs/local.toml` (gitignored) holds the real worker host alias,
  repo path, devices and a `never_commit` word list; `configs/local.example.toml` is the
  committed template with placeholders. `CLAUDE.local.md` (gitignored) holds personal context.
  CLAUDE.md, scripts and docs now say "the GPU worker", `<worker>`, `<repo>`.
- **Configurable backend** (`settings.py`, `jobs.py`, `job_runner.py`, `scripts/jobs.py`):
  `[backend] mode = "local"` (default) or `"remote"`, one job interface for both. Local jobs run
  detached with the same job folder layout as remote ones; `device = "auto"` picks cuda > mps >
  cpu. `remote_job.py` / `remote_run.py` now read the worker from the settings file. WSL jobs get
  the Windows repo path as `WIN_REPO` instead of a hard-coded `/mnt/d/...`.
- **Pre-commit privacy check:** blocks the local files, `.env`/key files, and added lines with
  tokens/keys, private/LAN/Tailscale IPs and `*.ts.net` names, home-folder paths, personal email
  addresses, and the values from `configs/local.toml`. It prints only file:line, never the text.
  Tested with planted values (all 5 kinds caught, plus both local files).

**Tests:**
- Local: a GPU check job ran detached and finished (Apple MPS); a failing job showed `failed`.
- Remote: **the PC was unreachable today** (SSH timed out), so it wasn't tested live. Offline,
  the new code builds *identical* launch scripts and job files to the old `remote_job.py` for an
  eval, a WSL training and a GPU check job (except the intended `WIN_REPO`), and parses the
  worker's status answers correctly. **Live check later the same day (PC back online): passed**
  (`jobs.py --backend remote` start / status with log tail / fetch of a GPU check job).

**Owner's decisions:** leave git history as it is (no rewrite); future commits use the GitHub
noreply address (set in this clone's git config).

## 2026-12-06 (afternoon): First local web app (private, no cloud)

**Stack (owner's decision): Python-only for now.** FastAPI (MIT) + uvicorn (BSD-3) serving plain
HTML/JS pages; no npm and no build step. Why not Next.js: its required dependency `caniuse-lite`
is CC-BY-4.0 (we allow CC BY only for training data) and its default image library pulls in
LGPL-3.0 `libvips` (details in `docs/licensing.md`). New in the lock: fastapi, starlette,
uvicorn, opentelemetry-api, all license-checked before installing.

**What it does** (`uv run python scripts/web.py` → http://127.0.0.1:8765):
1. choose a video on the Mac (streamed into `data/uploads/`, gitignored) or one already there;
2. pick a pitch calibration (auto-picked from a clip id in the file name) and the backend:
   this computer or the remote GPU worker (from `configs/local.toml`, nothing hard-coded);
3. follow progress (step k of n, detection frames, log tail); remote results are copied back
   automatically;
4. results page: radar video, team heatmaps, team shape, distance chart and a per-track table
   with the "unreliable" markings kept (hatched bars, ⚠ rows with the reason).
Private by design: listens on 127.0.0.1 only, rejects requests not addressed to localhost
(DNS-rebinding protection), no accounts. Server data is inserted into pages as text only.
One job = `scripts/analyse_video.py` (detect + shirt colours + track; with a calibration also
`coach_report.py` + `render_radar.py`; without one an annotated video and a note why there's no
radar). Input sources: fixed stadium cameras and handheld video (the team doesn't use Veo, owner
2026-12-06); removed the Veo assumptions from CLAUDE.md, README, docs and docstrings.

**End-to-end test:**
- PC needed a refresh first (the lock changed): pulled and re-ran `setup_windows_rocm.ps1`
  (added exactly the 4 new packages; `uv pip check` OK).
- Local: 20 s broadcast clip, quick test (100 frames), no calibration: 17 s, annotated video +
  note. Upload, progress and results all worked.
- Remote: **a 30 s piece of test clip M7** (first 725 frames, cut on the PC, copied to the Mac,
  then uploaded through the app as a user would), calibration auto-picked, run on the PC:
  first run ~1.5 min to update the PC and copy the 41 MB video, then 140 s of processing.
- **Bug found and fixed:** the coach outputs only showed tracks on screen for >= 30 s (written
  for 4-minute clips), so on a 29 s clip the distance chart and table were empty ("0 of 0").
  The cutoff is now min(30 s, half the clip); the shape plot's "< 1 min" caption (assumed 4 min)
  now says "< 25% of the clip". 4-minute results are unchanged.
- Re-run after the fix: 125 s on the PC; 24 tracks, 21 on screen for >= 14.5 s,
  **19 of 21 reliable**; teams blue vs white; the 2 flagged tracks swapped across teams (shirt
  colour 14-19% other team). Screenshots checked: every section renders.
- Second fix: while results were being copied back, the page could show them before the radar
  video arrived; results now appear only after the copy finishes.
- Radar dots are coloured per tracker ID, not by team; the page now says so.
  Next: colour the radar by team.

**Not done / next:** a calibration tool for the team's own cameras (without one, new videos get
no radar/heatmaps); radar coloured by team; a full-match timing on the PC (`--max-frames` off).

## 2026-12-06 (evening): Pitch calibration tool (fixed cameras) + "PC asleep" message

**Owner's decisions:** default backend set to **remote** (in the gitignored `configs/local.toml`);
the web server is opened only for tests and closed afterwards (no idle resource use).

**PC asleep / unreachable.** Before: an SSH failure while starting a job crashed the background
thread, and the analysis stayed "submitting" forever; a sleeping PC showed raw SSH errors. Now
`jobs.WorkerUnreachable` carries one plain message ("Can't reach the GPU PC. It's probably asleep
or switched off... Wake it up... A job that had already started keeps running on the PC."):
- home page: checks the PC when it loads (6 s timeout, cached 15 s) and shows the message with a
  "Check again" button next to the remote option;
- starting a remote analysis while it's unreachable is refused with that message (nothing half-started);
- an analysis page whose PC goes away says "Waiting for the GPU PC..." and keeps checking; copying
  results back is retried when the PC returns instead of failing the analysis.
Tested without touching the PC by pointing a scratch config at a name that doesn't exist (instant
failure) and at a reserved test address that never answers (timeout, like a sleeping PC).

**Calibration tool** (`/calibrate` in the web app; `src/soccer_analysis/calibrate.py`,
`landmarks.py`). Pick a video and a moment, enter the pitch size (outer size; the markings inside
are full-size by the Laws of the Game), click known points (37: corners, halfway line, centre
circle, penalty and goal areas, penalty spots and arcs, goal posts; numbered on a small pitch
diagram) and, where there are no landmarks, any number of points along straight lines
(touchlines, goal lines, halfway line, penalty-area lines). Zoom with the scroll wheel, drag to
move, undo, edit a saved one later. After each click it fits and draws the pitch lines over the
frame, so you can see whether they sit on the real lines. Saved to `data/calib/<name>.json`
(gitignored, with the clicks) and offered on the home page; the PC gets a copy with each analysis.

How the mapping is fitted (what I learned):
- A plain **homography** (flat pitch, ideal lens) from clicks alone was up to ~16 m wrong on the
  SoccerTrack panorama, along the near touchline where there are no landmarks to click: the
  wide-angle lens bends lines, and a smooth correction (spline) can't guess the bend between
  far-apart points.
- So the tool **measures the lens from the clicks**: a camera model (position, angle, focal
  length, centre, 2-3 lens-bending numbers; least squares from several starting guesses) in both of
  OpenCV's lens models, standard (ordinary lenses) and fisheye (the stitched panoramas), keeping the
  one that fits the clicks best in pixels. Points along a line become extra unknowns (where along
  the line each one is). Then the existing homography + optional spline on the straightened points.
- The **leave-one-out check** (leave one landmark out, predict it from the rest) is the accuracy
  shown to the user, but it can't see errors *between* points: with many line points the plain
  homography + spline looked best in it while being up to 15 m wrong. So the lens model is
  preferred whenever it worked, and the check only decides spline or not.
- Warnings only for clear outliers (> 4 m and > 3x the typical error; line points > 10 px and > 4x
  typical): corners at the edge of the clicks are naturally predicted worse, and warning on them
  was noise. Swapped landmarks show up at once (18-19 m).
- Bug found by the test harness, not the tool: OpenCV's standard lens formula folds points far
  outside the view back into the picture, so the simulated camera "saw" corners it couldn't.

**Test vs SoccerTrack's own calibration** (`scripts/check_calibration_tool.py`; error = distance
between where the two calibrations put the same image point, grid every 2.5 m; SoccerTrack's
calibration is itself only ~0.1-3 m accurate):

| Clicks | typical | 90% within | worst |
|---|---|---|---|
| **M7 frame, picked by eye** (16 landmarks; goal-area corners too blurry to place) | 1.68 m | 4.05 m | 6.81 m |
| **M7 by eye, + 11 points along the touchlines/goal line** | **0.98 m** | **2.15 m** | **4.07 m** |
| Dataset keypoints + 3 px random error, + lines (M7 / M2 / M9) | 1.49 / 1.25 / 1.44 m | 5.1 / 3.2 / 6.9 m | 8.1 / 5.0 / 14.3 m |
| Simulated ordinary stadium camera (1920x1080, barrel lens), 3 px error | 0.41 m | 0.89 m | 1.79 m |

On the M7 frame the tool's near touchline follows the painted line more closely than the
dataset's own calibration (which wobbles by a few pixels there), so part of the ~1 m is the
reference's error. The worst spots in the simulations are the far ends of the panorama, beyond the
clicks. Advice in the tool: 8+ points spread over the whole visible pitch, plus points along the
near touchline on wide-angle cameras. Fits take 1-7 s (more line points = slower).

**End to end on the PC** (about 4 minutes of PC time, the owner was told first): the 30 s M7 clip,
analysed through the web app with the hand-clicked calibration (copied to the PC automatically)
instead of the dataset's: 137 s; 24 tracks, 21 shown, **19 reliable, same as with the dataset's
calibration**; total distance of the 21 shown tracks 1,227 m vs 1,235 m (-0.6%); same teams.

Also: pitch size from the calibration now reaches the coach plots, team sides and radar (default
105 x 68 unchanged); own cameras have no outline file, so the metre pitch filter now runs from the
calibration alone (`{"calib_only": true}`). Regression check: coach outputs for the 4-minute M7
run are byte-identical before/after. Bug found: starting an analysis with an own calibration
crashed (outline lookup assumed `configs/calib/`); fixed.

## 2026-12-07: Team metrics without player IDs (step 1 of the team-level product)

**Owner's decision:** player-level work (ID correction, per-player stats) is on hold; build a full
team-level product first. Step 1 (this entry): team metrics that don't need player IDs. The Team
report page in the web app is next.

**Why no IDs:** on M7 only 2 of 33 long tracks stay one player (ID swaps), but 97% of boxes get the
right team from shirt colour. So each frame is measured on its own: take every box with a team
(`teams.box_teams`; goalkeepers and odd shirts left out), use its foot point in metres, compute the
team's numbers. A swapped ID changes nothing.

**Metrics** (`src/soccer_analysis/team_metrics.py`; measured every 0.2 s, one median per second,
charts show a 5 s average; distances "from own goal" so both teams read the same way):
- team position: the team centre's distance from its own goal line;
- defensive line height: mean distance of the back line from its own goal;
- width (across the pitch) and depth (along it): widest minus narrowest outfield player;
- compactness: area inside the team's outline (convex hull), smaller = more compact;
- distance between lines: back line to midfield, midfield to attack. The lines come from splitting
  the players (sorted by distance from their goal) into the three tightest groups, trying every
  split (back line and midfield 2+ players, attack 1+). No formation needed, but a full-back who
  pushes up counts as midfield.
- A team is measured only when 7+ of its 10 outfield players are on screen (here 95-97% of seconds).

**Check against the labels (M7, 4 min, test clip; used only for checking, nothing tuned on it).**
Same metrics from the labelled players' positions (same calibration, so this measures detection
and team errors, not calibration error), compared on the 5 s averages the charts show:

| Metric | typical error | 90% within | clip average ours / truth (team A, team B) |
|---|---|---|---|
| team position | 0.2 m | 1.7 m | 47.2 / 47.4 m, 49.7 / 49.7 m |
| defensive line | 0.1 m | 0.8 m | 34.2 / 34.1 m, 38.4 / 38.4 m |
| depth | 0.1 m | 1.7 m | 35.3 / 35.7 m, 31.1 / 31.5 m |
| back line to midfield | 0.2 m | 1.9 m | 15.3 / 15.4 m, 12.2 / 12.3 m |
| midfield to attack | 0.1 m | 2.1 m | 13.5 / 14.0 m, 13.8 / 13.8 m |
| width | 0.3 m | **9.6 m** | 34.5 / 37.2 m, 37.4 / 35.5 m |
| area | 11 m² | **152 m²** | 809 / 875 m², 775 / 761 m² |

(Averages compared over the same seconds: ours skips seconds with < 7 players seen.)

What I learned:
- Averages-based numbers (position, defensive line, line gaps) are robust: one missing or wrong
  player moves a mean only a little.
- Extremes-based numbers (width, area) are fragile: they depend on the single widest player. Two
  failure kinds are visible in `width.png`: a box given the wrong team far from its real team
  (team B jumps to 63 m wide for a few seconds at 0:12), and a missed wide player (team A during
  the crowded set piece around 2:20-2:40, where everyone except one white player is in the box).
- My first comparison of clip averages was unfair (3 m apart) because truth included the seconds
  ours skips; comparing over the same seconds fixed it.
- Possible next fixes for width/area: drop a player far from all teammates when only one box says
  so, or use the second-widest player; decide after seeing the team's own footage.

Outputs (gitignored): `outputs/team/128057/overview.png` (all charts), one PNG per metric,
`team_metrics.csv` (per second), `team_metrics.json` (averages + check). Runs in ~4 s on the Mac.

## 2026-12-07 (later): Team report page (step 2 of the team-level product)

**What:** `/analysis/<name>/team` in the web app (link "Team report" on each results page):
plain-language coaching notes from the team metrics, each with ▶ time buttons that jump the
analysed video to that moment (2 s early), with the radar beside it in step. Owner's rules:
notes state only what the numbers support; an LLM is optional and configurable, rule-based is
the default; no API keys in the repo.

**How the notes are made** (`src/soccer_analysis/team_report.py`): fixed sentences filled with
measured numbers, no causes, no advice ("you judge why in the video"). Kinds:
- summary per team (centre, back line, depth, gaps between lines; furthest-up/deepest moments);
  width and area only as averages, marked "less certain" and worded "give or take a few metres";
- the two teams compared (only if averages differ by 3+ m);
- situations lasting 8+ s on the 5 s average: defending deep (back line < 25 m from own goal),
  high line (> 45 m), big gap between lines (> 20 m), stretched (> 50 m deep), compact (< 30 m);
- fast shifts: the team centre moving 25+ m within 10 s;
- at most 3 per kind and team (longest/biggest).
Thresholds are coaching rules of thumb, fixed in code (`RULES`) before looking at the notes, not
tuned on the test clip; the page lists them under "How the notes are made".

**Every note carries a checkable claim** (e.g. `{"type": "episode", "metric": "def_line_m",
"op": "<", "value": 25, "start": 114, "end": 156}`), so `verify()` can re-test it on other data.

**Test on M7 (test clip, 4 min; only used for checking).** The 4-min video is only on the PC (asleep
today), so I made the analysis from the existing tracked run (`analyse_video.py --reuse-run ...
--register`, 38 s on the Mac) and re-tested every note on the labelled positions:
**28 of 29 notes hold.** The one that doesn't: "Team A furthest up: 90 m at 2:41"; the labels say
95 m at that moment (a crowded set piece, players hidden behind each other). It's shown on the page
as "✗ not on labels". Two lessons on the way:
- my first check said 26/29 because it compared our averages with truth averages over *all*
  seconds, while ours skip seconds with < 7 players seen (same mistake as yesterday, now built
  into `verify(ps_ours=...)`);
- width/area averages are 2-3 m off, which is why they're "less certain"; the note now says how
  precise it is and is checked at that precision (4 m / 15%).

**Video links tested in a real (headless) Chrome:** a scratch copy of the analysis pointed at the
first 30 s of M7 (checked to line up with the 4-min run by drawing its boxes on a frame). Clicking
"▶ 0:11 peak" jumped the real video to 0:09 and the radar with it (both at ~0:11 after 2.5 s of
play); "▶ 0:26 start" likewise; on the 4-min analysis the buttons drive the radar (2:41 shows
the play crowded into the left box, as the note says). The page confirms each jump from the
video's own position ("Video at 0:09"). Driven with a tiny stdlib WebSocket client for Chrome's
debugging protocol (scratch only, no new package).

**Optional LLM** (`report_llm.py`; `[report]` in configs/local.toml, off by default; example in
`configs/local.example.toml`): any OpenAI-style endpoint, e.g. a local Ollama (no account); a
key only via an environment variable whose *name* is configured. The LLM sees only the finished
notes; a rewording is kept only if it has exactly the same numbers and times and isn't much
longer; the rule-based text is always one click away. Tested with a fake local server: a
rewording that added "after 90 minutes" and one that dropped its times were rejected, 27/29
kept, the key arrived as a header, results cached. Limitation: an invented claim without a
number can't be caught mechanically; the prompt forbids it and the original stays visible.
No real LLM tested (none installed; the owner's "no cloud accounts" rule stands).

Also: `#t=SECONDS` links open the report at a moment; team metrics + report are now made by every
calibrated analysis (step 2 of analyse_video.py).

## 2026-12-10: Static demo site (M7, read-only, ready for Vercel)

**Goal:** a page to show people what the project does, with no uploads, no processing, no backend and
nothing that contacts the PC. Mac only; nothing deployed (the owner deploys it).

**What it is:** `demo/` holds the page (index.html, demo.js, demo.css, vercel.json);
`scripts/build_demo.py` adds the media and data into `outputs/demo-site/` (gitignored, because the
pre-commit hook rightly blocks videos in git). The page shows:
- the **camera clip** (first 29 s of M7, the only part of the video on the Mac; 1600 px wide,
  H.264 CRF 32, no sound: 2.5 MB) next to the **radar** of the whole 4 minutes (690 px, 2.6 MB);
- the **Team report**: the same 29 notes as the web app, built fresh from the team metrics and
  re-checked on the labels (28 of 29 hold, same as 2026-12-07), with ▶ time buttons;
- the **charts** (reduced to 256 colours: 0.77 MB → 0.30 MB for the overview), and an accuracy line;
- **credits**: SoccerTrack v2 (Atom Scott et al.), CC BY 4.0 link, dataset/code/paper links,
  citation, "public research match, not our team", what we changed, and "not endorsed".
Total: 15 files, 5.9 MB; the build takes about 17 s.

**How the time buttons work without a server:** the data is a script file (`data.js`), not fetched,
so the page also works when opened straight from disk. The radar is the clock (it covers everything);
the camera follows it while the moment is inside the clip and is dimmed after that, with a note.
44 of the 50 buttons are after 0:29, so they play the radar only (marked "· radar").

**Safety:** vercel.json sets a Content-Security-Policy that only allows the site's own files and
blocks all network requests (`connect-src 'none'`), plus nosniff / no-referrer. The build script
scans every text file for home-folder paths, the values in configs/local.toml, private IPs and
emails, and deletes the output if it finds one. Tested by planting a fake home path and a real
local value in a copy: both were caught.

**Tests (headless Chrome, Mac):** served with the same headers as Vercel by a small test server that
supports partial video requests, like Vercel does:
- no security-policy violations, and all 8 charts load;
- ▶ 0:05 put the radar at 5.48 s and the camera at 5.47 s;
- ▶ 2:41 put the radar at 161.5 s, with "radar only";
- a `#t=83` link opened at 83 s;
- opening `index.html` as a file works the same.

Python's built-in `http.server` can't serve parts of a file, so seeking breaks with it: the README
says to double-click the file instead. The gstack browse tool was killed on start (exit 137), so I
used last session's stdlib DevTools script again.

**Deploy (owner, by hand):** `npx vercel deploy outputs/demo-site`, then `... --prod`. Steps are in
`demo/README.md`. The Vercel CLI is Apache-2.0 (checked with npm); it's a tool on the owner's
machine, not a project dependency.

**Open:** with the full 4-minute M7 video (on the PC, about 330 MB) the camera could cover every
button: about 20 MB at the same settings. Not done: it needs the PC, and the brief said small.
