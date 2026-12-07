# Evaluation results

Scores of our detector + tracker against labelled ground truth. Add a new row/section for
every model change, and always compare on the same clips. **The official test split (M7 + M9)
is the headline number.**

## How to read the metrics

All scores are 0–100 (higher is better), except ID switches, FP and FN (lower is better).

| Metric | In one plain sentence |
|---|---|
| **HOTA** | One overall score that balances *finding the players* and *keeping the same ID on the same player*, averaged over strict and loose box-overlap requirements. |
| DetA | The detection half of HOTA: how well our boxes match the labelled players. |
| AssA | The association half of HOTA: how consistently each labelled player keeps one of our IDs over time. |
| MOTA | 100 × (1 − (missed + false boxes + ID switches) / labelled boxes); goes negative when there are many false boxes. |
| IDF1 | The share of boxes matched to the *right identity* across the whole clip. |
| ID switches | How many times a labelled player's matched track ID changed. |
| FP / FN | Our boxes with no labelled player / labelled players we missed (at 50% box overlap). |

Computed with Roboflow `trackers.eval` (Apache-2.0, a port of TrackEval) via
`scripts/evaluate_mot.py`.

## SoccerTrack v2 `mot/` (10 × 4-min panoramic clips, 25 fps)

Resolution: 8 clips are 4096×1080 (132877: 4096×1084); 117092 is 3840×1906 and 132831 (M9) is
3840×1504. The two taller clips get fewer, larger tiles (3 instead of 5), so less zoom.

Data: SoccerTrack v2 v1.2 (CC BY 4.0; see `attributions.md`). Ground truth: all 22 players
(incl. goalkeepers) in every frame; **no ball, no referees**. Splits from the SoccerTrack
Challenge 2025: test M7 (128057) + M9 (132831), validation M2 (117093) + M10 (132877), train the
other six.

### 2026-11-30: baseline "before training": RF-DETR Medium (pretrained COCO) + ByteTrack

Settings: RF-DETR Medium (576 px input), person threshold 0.5, ByteTrack (`trackers`,
lost_track_buffer 30, activation 0.5), duplicate-box removal IoU 0.7. Run on the GPU PC
(RX 7900 XTX, ROCm 7.2.1) at **23.4 fps**: 59,842 frames in 43 min.

| Split | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| **Test (M7 + M9)** | **19.3** | 33.8 | 11.2 | 19.3 | 21.6 | 1,557 | 104,233 | 106,364 |
| Validation (M2 + M10) | 21.5 | 31.7 | 14.9 | 9.6 | 23.8 | 1,524 | 129,749 | 105,978 |
| All 10 clips | 18.4 | 30.7 | 11.3 | 7.3 | 19.3 | 9,142 | 616,060 | 595,642 |

Per clip, HOTA ranges from 11.9 (117092) to 23.8 (132877).

**Why the scores are low** (diagnosed on clip 117093):
1. **Loose boxes.** The 4096×1080 panorama is squashed into a 576×576 square, so players
   (~16–29 px wide) lose ~7× horizontal detail. Our boxes are a median **32% too wide**.
   81% of players have *some* overlapping box, but only 57% reach the 50% overlap the metrics
   require. Each loose box counts as both a false positive and a miss.
2. **Broken tracks.** **127 track IDs for 22 players** over 4 minutes (median track ≈ 27 s),
   so AssA is low. A 300-frame excerpt scored HOTA 50 (AssA 54), because short clips hide
   fragmentation.
3. **Far-side players missed.** The match rate dropped to ~25% in stretches where play was on
   the far side of the pitch (smaller players).
4. Referees and other non-players that we track aren't in the ground truth, so they count as
   false positives.

Checks that ruled out evaluation bugs: perfect self-score (100) on our own tracks; frames are
0-based, and the wrong base (1) scored lower; the best frame offset between our tracks and
the labels is 0 throughout the clip (no drift).

### 2026-11-30: + automatic tiling (test split only)

Same model and tracker; very wide frames are now cut into 5 overlapping 1080×1080 tiles
(`tiling.py`). Run as a background job on the GPU PC: 2 clips, 11,952 frames in 24 min
(**8.3 fps**).

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Baseline (no tiling) | 19.3 | 33.8 | 11.2 | 19.3 | 21.6 | 1,557 | 104,233 | 106,364 |
| **Tiling** | **30.1** | **45.7** | **20.0** | **30.4** | **28.4** | 1,361 | 158,083 | **23,579** |

Per clip: M7 (128057) HOTA 34.1 / MOTA 59.9; M9 (132831) HOTA 26.6 / MOTA 0.9. Players tracked
for most of the clip: 6 → 39 (of 44); players mostly lost: 3 → 0.

**What changed:**
- Missed players fell 78%, and loose boxes are no longer the main problem.
- **False boxes rose 52%:** sharper tiles let the detector find people the labels don't
  include. In M9, 49% of our boxes match no labelled player; only 7% of those are loose boxes
  on real players. Of the rest, 54% are below all players (near touchline, benches,
  near-side people), 43% at pitch height (likely referees, linesmen, people beside the pitch
  ends) and 3% in the far stands.
- **ID keeping is still weak** (AssA 20).

**Next ideas:**
- Keep only people inside the pitch area (a pitch polygon/mask; for the fixed SoccerTrack
  camera one polygon per match, for moving cameras a per-frame homography in Phase 3).
- Recognise referees (team/role classification).
- Improve tracking (re-ID / longer track memory).

### 2026-12-01: + automatic tiling, all 10 clips

Same settings as the tiled test run above. Background job on the GPU PC: the 8 new clips took
1 h 51 min (~14 min per 4-min clip, **~7.1 fps**); the 2 test clips reused cached detections.

| All 10 clips | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN | Mostly tracked | Mostly lost |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (no tiling) | 18.4 | 30.7 | 11.3 | 7.3 | 19.3 | 9,142 | 616,060 | 595,642 | 30 | 19 |
| **Tiling** | **29.6** | **43.1** | **20.5** | **20.3** | **27.4** | **6,693** | 929,620 | **112,808** | **197** | **0** |

(Mostly tracked / lost: of 220 labelled players, 22 per clip.)

| Clip | Baseline HOTA | Tiled HOTA | Tiled MOTA | Tiled FP |
|---|---|---|---|---|
| 117092 (M1) | 11.9 | 16.5 | −33.1 | 140,831 |
| 117093 (M2, val) | 18.7 | 27.0 | −2.9 | 127,028 |
| 118575 | 17.5 | 29.4 | 27.4 | 83,165 |
| 118576 | 16.9 | 29.2 | 30.9 | 81,562 |
| 118577 | 17.9 | 35.8 | 64.9 | 37,755 |
| 118578 | 16.1 | 26.1 | 3.9 | 120,291 |
| 128057 (M7, test) | 22.6 | 34.1 | 59.9 | 45,725 |
| 128058 | 19.9 | 29.8 | 43.8 | 64,358 |
| 132831 (M9, test) | 15.8 | 26.6 | 0.9 | 112,358 |
| 132877 (M10, val) | 23.8 | 39.6 | 7.5 | 116,547 |

**Takeaways:**
- Tiling helps on **every** clip (HOTA +4.6 to +17.9). The all-clip result (29.6) matches the
  test split (30.1), so the test gain wasn't luck.
- Misses fell 81% and no player is "mostly lost" any more.
- **False boxes are now the main problem** (+51%, 930k vs 113k misses). Clips with low MOTA
  (117092, 117093, 118578, 132831, 132877) are the ones with >110k false boxes, i.e. many
  non-players visible (benches, staff, referees). Keeping only people on the pitch should help
  MOTA most.
- Validation split (M2 + M10), re-scored from the cached detections:

| Validation (M2 + M10) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Baseline (no tiling) | 21.5 | 31.7 | 14.9 | 9.6 | 23.8 | 1,524 | 129,749 | 105,978 |
| **Tiling** | **33.8** | **41.0** | **27.9** | 2.3 | **31.5** | **987** | 243,575 | **11,984** |

### 2026-12-01: + pitch filter (test split only)

Same detections as the tiled run (reused, not re-detected); before tracking, person boxes whose
**foot point** (bottom-centre) is outside the pitch outline are removed. Allowed margin outside
the line: 0.2 × box height (min 4 px), chosen up front, **not tuned on the test clips**. The
outlines are hand-marked once per camera along the outer white lines
(`configs/pitch/soccertrack-v2/<seq>.json`, `src/soccer_analysis/pitch.py`). Scored on the
Mac (tracking + scoring only, ~17 s; the Mac reproduces the PC's tiled score exactly, 30.094).

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Baseline (no tiling) | 19.3 | 33.8 | 11.2 | 19.3 | 21.6 | 1,557 | 104,233 | 106,364 |
| Tiling | 30.1 | 45.7 | 20.0 | 30.4 | 28.4 | 1,361 | 158,083 | 23,579 |
| **Tiling + pitch filter** | **33.3** | **55.7** | 20.0 | **59.8** | **32.3** | 1,394 | **79,689** | 24,699 |

Per clip: M7 HOTA 34.1 → 34.2 (MOTA 59.9 → 61.7); **M9 HOTA 26.6 → 32.1 (MOTA 0.9 → 57.8)**.

- **False boxes halved** (158k → 80k). The filter removed 21% of person detections in M7 and
  55% in M9 (M9 has benches, a practice area and a coach on the near side).
- **It keeps 99.3% (M7) / 99.5% (M9) of labelled players.** The few lost are at the lines:
  a corner kick at M7's near-left corner, throw-ins, and a stretch on M9's far touchline. Misses
  rose by 1,120 (+5%).
- HOTA gains less than MOTA because **ID keeping (AssA 20) is unchanged**: that's now the
  biggest weakness.
- Not yet done: outlines for the other 8 clips (needed before a full 10-clip run).

### 2026-12-01: pitch outlines from SoccerTrack's keypoints

The hand-marked outlines were replaced by outlines built from SoccerTrack v2's annotated pitch
keypoints (`raw/<seq>/<seq>_keypoints.json`, 54 points on the outer lines per clip;
`scripts/pitch_from_keypoints.py`). Now all 10 clips have one (`configs/pitch/soccertrack-v2/`).
The hand outlines are kept in `configs/pitch/soccertrack-v2-hand/` for comparison.

Check against the hand outlines: area overlap (IoU) **96.7% (M7), 97.4% (M9)**; boundary gap
median 5–7 px, 90th percentile ≤ 17 px. The largest gap (34 px) is M7's far-right corner, where
the keypoint outline follows the line and the hand outline cut the corner too wide.

| Test (M7 + M9), tiling + pitch filter | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Hand outlines | 33.3 | 55.7 | 20.0 | 59.8 | 32.3 | 1,394 | 79,689 | 24,699 |
| **Keypoint outlines** | **33.7** | **57.7** | 19.8 | **64.6** | 32.2 | 1,421 | **66,655** | 25,036 |

### 2026-12-01: tracker: OC-SORT + offline stitching (test split scored once)

Settings were **chosen on the 8 non-test clips** (train + validation), then scored on test once,
so the test score isn't tuned to the test clips. All runs reuse the tiled detections and the
keypoint pitch filter; only tracking changes (Mac, CPU, ~1 min for 8 clips).

Tuning clips (8 non-test clips combined):

| Tracker | HOTA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|
| ByteTrack (current default) | 34.6 | 20.3 | 68.3 | 33.1 | 5,321 | 235,778 | 92,336 |
| ByteTrack + stitching | 34.9 | 20.9 | 67.0 | 34.5 | 5,025 | 254,179 | 88,488 |
| C-BIoU (buffer 150) | 36.7 | 21.9 | 74.5 | 34.7 | 3,620 | 143,633 | 121,492 |
| OC-SORT (buffer 150, GIoU) | 37.4 | 23.8 | 70.1 | 37.3 | 3,387 | 94,707 | 216,361 |
| OC-SORT, confidence 0.4 | 37.3 | 23.0 | 73.3 | 36.8 | 4,170 | 126,663 | 150,154 |
| **OC-SORT + stitching** | **38.9** | **24.9** | **73.9** | **40.2** | **2,434** | 110,206 | 162,003 |

(Validation-only sweeps also showed: a longer ByteTrack memory (75–300 frames) doesn't help;
OC-SORT's IoU threshold and confirmation frames barely matter; GIoU/DIoU/BIoU ≈ +0.3–0.4 HOTA.
Stitching: max gap 50 frames beat 100 and tighter/looser distance limits; gap filling 25 ≈ 50
frames.)

Test (M7 + M9):

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| ByteTrack (keypoint pitch filter) | 33.7 | 57.7 | 19.8 | 64.6 | 32.2 | 1,421 | 66,655 | 25,036 |
| OC-SORT | 35.0 | 57.7 | 21.4 | 68.6 | 35.2 | 745 | 17,267 | 64,438 |
| **OC-SORT + stitching** | **36.3** | **60.8** | **21.8** | **73.5** | **37.4** | **567** | 21,232 | 47,992 |

Per clip (ByteTrack → OC-SORT + stitching): M7 HOTA 35.7 → 39.6, MOTA 73.7 → 83.4;
M9 HOTA 31.5 → 32.5, MOTA 55.5 → 63.5. Stitching made 43 (M7) and 80 (M9) joins.

- **ID switches −60%** (1,421 → 567), IDF1 +5.2.
- OC-SORT uses only detections ≥ 0.5 confidence (no low-confidence second pass), so it misses
  more players, especially on M9 (taller frame, less zoom, lower confidences). Stitching's gap
  filling wins about half of that back.
- **AssA is still only ~22**: 80 (M7) and 164 (M9) track IDs remain for 22 players. A diagnosis
  on validation found about 2/3 of ID changes are *swaps* (the old ID lives on with another
  player) and 1/3 *breaks*; swaps need appearance (shirt colour / re-ID), which needs the video
  frames (a GPU-side stage).

### 2026-12-01: + shirt colours (test split scored once)

Shirt-colour histograms (`appearance.py`, 28 bins, grass removed) for every person box ≥ 0.5
confidence; computed on the GPU PC for all 10 clips in 4 min 20 s (4 clips in parallel,
45–99 fps each). Used by the stitching step (`--colour`): **cut a track where its colour
changes** (mean of the 10 described boxes before vs after > `split_dist`) and **only join tracks
with similar colours** (≤ `link_dist`). Tuned on the 8 non-test clips (OC-SORT + stitching
+ keypoint pitch filter as the base):

| Tuning clips (8) | HOTA | AssA | IDF1 | ID switches | track IDs |
|---|---|---|---|---|---|
| No colour | 38.9 | 24.9 | 40.2 | 2,434 | 956 |
| Colour gate only (link 0.30) | 39.0 | 25.0 | 39.5 | 2,482 | 1,139 |
| Cut only (split 0.35) | 40.1 | 26.4 | 41.5 | 2,321 | 934 |
| Cut 0.35 + gate 0.30 (first guess) | 36.9 | 22.3 | 34.9 | 2,980 | 2,148 |
| Cut 0.25 + gate 0.30 | 32.4 | 17.2 | 28.7 | 3,805 | 2,997 |
| Cut 0.35 + gate 0.55 | 41.2 | 27.7 | 42.2 | 2,254 | 1,048 |
| **Cut 0.40 + gate 0.60 (chosen)** | **41.3** | **27.9** | **42.5** | 2,264 | 1,032 |
| Cut 0.30 + gate 0.60 | 41.1 | 27.7 | 42.5 | 2,283 | 991 |
| Cut 0.35 + gate 0.75 | 40.3 | 26.6 | 41.8 | 2,290 | 948 |

A strict colour gate hurts: the same player's shirt looks different in light/shade and poses,
so true joins get refused. Around cut 0.35–0.40 / gate 0.55–0.60 the scores are flat (±0.2).

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| OC-SORT + stitching | 36.3 | 60.8 | 21.8 | 73.5 | 37.4 | 567 | 21,232 | 47,992 |
| **+ shirt colours** | **37.8** | **60.9** | **23.5** | **73.5** | **39.1** | **541** | 21,142 | 47,859 |

Per clip: M7 HOTA 39.6 → 41.4; M9 32.5 → 33.6. Colour cuts: 117 (M7), 53 (M9).
Still 84 (M7) / 176 (M9) track IDs for 22 players: colour can't tell **teammates** apart,
and most remaining breaks are long gaps the stitcher doesn't bridge.

### 2026-12-02: + long-gap re-joining (test split scored once)

**Diagnosis first** (8 tuning clips, current default): of 3,405 remaining ID changes, only 10%
are gaps (old track ended before the new one started), and only ~8% are gaps longer than the
2 s the first stitching pass covers. The other **90% happen while the old track is still
running**: 51% swaps (the old ID moves to another labelled player within 2 s), 29% flicker
(the player returns to the old ID within 2 s: two tracks taking turns on one player), 13% the
old ID ends soon after, 7% the old ID lives on matching nobody.

**Second stitching pass** for gaps of 51 .. `long_gap` frames: same matching, own distance
limit (`long_base_dist` + `long_speed_slack` × gap seconds, in box heights), end speed trusted
for only 1 s, colour limit 0.6, no gap filling. Tuning clips (base 41.27):

| long_gap (frames) | HOTA | AssA | IDF1 | ID switches | track IDs |
|---|---|---|---|---|---|
| off | 41.27 | 27.9 | 42.5 | 2,264 | 1,032 |
| 125 | 41.54 | 28.3 | 44.0 | 2,158 | 727 |
| 250 | 41.90 | 28.7 | 45.8 | 2,120 | 527 |
| **250, base distance 2.0 (chosen)** | **41.97** | **28.8** | **45.9** | **2,112** | 505 |
| 375 | 41.71 | 28.5 | 45.9 | 2,133 | 445 |
| 500 | 41.54 | 28.3 | 45.7 | 2,134 | 382 |

(Speed slack 0.5 / 2.0 and colour limit 0.45 at 250 frames: all within 0.05 HOTA.)

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| + shirt colours | 37.8 | 60.9 | 23.5 | 73.5 | 39.1 | 541 | 21,142 | 47,859 |
| **+ long-gap re-joining** | **39.4** | 60.8 | **25.7** | 73.6 | **43.1** | **492** | 21,142 | 47,859 |

Per clip: M7 HOTA 41.4 → 42.2 (track IDs 84 → 49); M9 33.6 → 36.2 (176 → 72). 35 (M7) and 104
(M9) long joins.

**Summary of the test split so far:** baseline 19.3 → tiling 30.1 → pitch filter 33.7 →
OC-SORT + stitching 36.3 → shirt colours 37.8 → long-gap re-joining **39.4**.
Remaining: swaps between nearby players (mostly teammates, same colours) and flicker.

### 2026-12-02: "flicker" fixes: hole merging + dropping gap-filled duplicates (no gain; off)

Flicker = a labelled player switches from our track A to B and back to A within 2 s
(915 of the 3,405 remaining ID changes on the 8 tuning clips). Diagnosis with the labels:

| Flicker type (tuning clips) | Share | Back after (median) |
|---|---|---|
| Two labelled players overlapping, IDs exchanged | 48% | 2 frames |
| Two labelled players overlapping, old ID on nobody | 12% | 2 frames |
| One player, duplicate track (always a **gap-filled** box over a real one) | 19% | 3 frames |
| One player, old track paused, another track covers the pause | 20% | 26 frames |

In the "paused" type, the covering track is a short piece inside the gap only 1% of the time;
88% of the time it is the **neighbouring player's long track** (the front player's box covers
the hidden player). So flicker is mostly **occlusion between two different players**, not one
player with two tracks. Merging tracks can't fix that.

Built and tuned anyway (`stitch.py`, both off by default):

| Tuning clips (8) | HOTA | AssA | IDF1 | ID switches |
|---|---|---|---|---|
| Current default | 41.970 | 28.85 | 45.94 | 2,112 |
| Drop gap-filled boxes overlapping another track's real box (IoU > 0.5) | 41.909 | 28.84 | 45.91 | 2,738 |
| Same, IoU > 0.3 | 41.847 | 28.83 | 45.89 | 2,806 |
| Hole merge, holes ≤ 50 frames | 41.973 | 28.85 | 45.95 | 2,108 |
| Hole merge, ≤ 125 frames | 41.973 | 28.85 | 45.95 | 2,102 |
| **Hole merge, ≤ 250 frames (best)** | **41.973** | 28.85 | 45.95 | 2,101 |

Dropping filled boxes creates new gaps (more ID switches). Test, scored once with the best
(hole merge ≤ 250): **HOTA 39.408 → 39.413** (5 merges on the two clips): no real change, so the
default stays as it was (`HOLE_MAX = 0`, `FILLED_DUP_IOU = 0`).

**What would help instead:** keeping IDs right **through occlusions** between nearby players,
e.g. a re-ID appearance model that can tell individuals (incl. teammates) apart, or using the
pitch position (homography) so two players' predicted paths are compared in metres.

### 2026-12-02: pitch metres: calibration + tracker gated by real distance (test split scored once)

**Calibration** (`calibration.py`, `configs/calib/soccertrack-v2/<seq>.json` from the dataset's
65 pitch keypoints + fisheye lens model): image pixel → pitch metres = fisheye undistortion →
homography → thin-plate spline on the leftover error (passes exactly through all 65 points).
Check, leaving out one interior keypoint at a time and predicting it:

| Mapping (interior keypoints left out) | 128057 | 132831 | 117092 |
|---|---|---|---|
| Homography on the raw image (median over all points) | 6.0 m | 7.2 m | 7.0 m |
| Spline only | 0.1–11.0 m | 0.1–10.3 m | 0.1–10.7 m |
| **Fisheye + homography + spline (used)** | **0.1–3.0 m** | **0.4–3.0 m** | **0.1–5.4 m** |

Labelled players mapped this way land on the pitch; their foot points jitter 0.1–0.4 m.
Detected foot points vs labels: far side median 0.5–0.6 m off (90th pct 1.3–1.6 m), near side
0.1 m (0.3 m); one pixel of foot height is ~0.45 m of depth on the far side, ~0.08 m on the near
side. Pairs of labelled players whose image boxes overlap (IoU > 0.3) are a median **2.6 m**
apart on the pitch (25% within ~1.3 m).

**Tuning (8 non-test clips), tracker (stitching in box heights):**

| Tracker | HOTA | AssA | IDF1 | ID switches | track IDs |
|---|---|---|---|---|---|
| Current default (image boxes) | 41.970 | 28.85 | 45.94 | 2,112 | 505 |
| Track metre boxes, 1 m (+ 0.1 × box height uncertainty) | 32.849 | 18.32 | 30.27 | 4,976 | 1,326 |
| Metre boxes, 2 m + 0.2 | 38.092 | 23.97 | 38.63 | 3,104 | 791 |
| Metre boxes, 3 m + 0.3 | 39.348 | 25.45 | 41.25 | 2,800 | 680 |
| Metre boxes, 4 m + 0.5 | 39.457 | 25.63 | 41.48 | 2,948 | 635 |
| Gated GIoU: −0.015 per metre (from 0 m) | 42.198 | 29.18 | 45.69 | 2,137 | 516 |
| Gated, −0.03 / m from 0 m | 41.995 | 28.88 | 45.16 | 2,103 | 514 |
| Gated, −0.05 / m beyond 1 m | 41.852 | 28.68 | 45.13 | 2,115 | 512 |
| Gated, −0.1 / m beyond 2 m | 42.234 | 29.21 | 46.26 | 2,128 | 519 |
| Gated, −0.02 / m beyond 3 m | 41.974 | 28.87 | 45.51 | 2,115 | 507 |
| **Gated, −0.05 / m beyond 3 m (chosen)** | **42.405** | **29.44** | **46.14** | 2,108 | 511 |
| Gated, −0.2 / m beyond 3 m | 42.051 | 28.96 | 45.84 | 2,106 | 509 |
| Gated, −0.05 / m beyond 5 m | 42.116 | 29.05 | 45.94 | 2,102 | 501 |
| Gated, −1 / m beyond 2 m / 5 m (near-hard gate) | 41.720 / 41.656 | | | | |

Tracking metre boxes loses: the image box's size/shape helps tell neighbours apart, and foot
points of partly hidden players are metres off on the far side. (The metre-box scale given to
the Kalman filter, 1–50 px per metre, changed nothing.) The **gated** version keeps image boxes
and subtracts a penalty from the GIoU for every metre beyond 3 m between the predicted and
detected foot points. Per clip vs the default: 6 of 8 up (117093 +1.2, 118577 +1.0), 128058
equal, 132877 −0.2. The results are noisy (41.4–42.4 across settings).

**Tuning, stitching in metres** (gated tracker; default = box heights 42.405):

| Re-joining distances | HOTA | track IDs |
|---|---|---|
| Metres: 1.5 m + 3 m/s; long gaps 4 m + 2 m/s | 40.707 | 662 |
| Metres: 3 m + 5 m/s; long 8 m + 3 m/s | 41.328 | 496 |
| Metres: 4 m + 6 m/s; long 15 m + 3 m/s (best) | 41.601 | 456 |
| Metres: 8 m + 8 m/s; long 20 m + 4 m/s | 41.251 | 433 |
| Box heights + metre veto 3 m + 4 m/s | 41.027 | 575 |
| Box heights + veto 8 m + 6 m/s | 42.087 | 513 |
| Box heights + veto 12 m + 8 m/s (≈ no veto) | 42.419 | 512 |

Metres lose here because tracks end/start exactly when a player is partly hidden: foot points in
the 5 frames at track ends are worse (90th pct 1.4–1.8 m vs 0.8–1.1 m mid-track), so metre limits
refuse correct links. Stitching stays in box heights (`metres`, `veto_base_m` off by default).

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Long-gap re-joining (previous default) | 39.4 | 60.8 | 25.7 | 73.6 | 43.1 | 492 | 21,142 | 47,859 |
| **+ pitch calibration, gated tracker** | **39.9** | 60.9 | **26.3** | 73.6 | **44.2** | **485** | 21,100 | 47,865 |

Per clip: M7 HOTA 42.24 → **43.37** (IDF1 44.4 → 47.0, ID switches 274 → 263, 47 track IDs); M9
36.17 → **35.92** (IDF1 41.8 → 41.2, 218 → 222; 71 IDs). Mixed per clip, +0.5 combined.
Run: `--calib-dir configs/calib/soccertrack-v2` (run name `...-colour-gated`).

**Radar:** `scripts/render_radar.py` draws the mapped tracks as a top-down pitch video, next to
the labelled players (M7, first 30 s: `.../rfdetr-medium-tiling-auto-pitch-ocsort-stitch-colour-gated/128057/radar.mp4`).

### 2026-12-02: pitch filter in metres, per track (test split scored once)

Bug seen in the M7 radar: the per-box image filter (foot point ≤ 0.2 × box height outside the
outline) dropped players stepping off the pitch (throw-ins, corners), so they came back with a
new ID. On the 8 tuning clips, labelled players are outside the lines in 0.5–1.5% of boxes (up to
~5 m), and the old filter dropped 0.1–0.7% of labelled boxes. Detections 3–6 m outside the lines
are 8–9% of all boxes on some clips (benches, staff), so a wider per-box margin alone isn't
enough. New (needs a calibration): drop boxes > `margin_m` outside before tracking, then drop
tracks whose share of boxes "on the pitch" (≤ `track_margin_m` from the lines; negative = inside)
is below `track_min_frac`.

| Tuning clips (8), gated tracker | HOTA | DetA | AssA | MOTA | IDF1 | FP | FN | track IDs |
|---|---|---|---|---|---|---|---|---|
| Old per-box filter (outline) | 42.405 | 61.53 | 29.44 | 74.02 | 46.14 | 110,240 | 161,284 | 511 |
| 5 m per box; tracks ≥ 50% within 1 m outside | 42.171 | 61.20 | 29.27 | 73.36 | 45.75 | 118,951 | 159,551 | 453 |
| same, 3 m per box | 42.175 | | | | | | | 457 |
| 5 m; tracks ≥ 50% on/inside the lines (0 m) | 42.912 | 63.35 | 29.29 | 77.28 | 46.76 | 76,965 | 160,270 | 434 |
| 5 m; ≥ 50% at least 0.5 m inside | 42.879 | | | | | 73,475 | | 432 |
| 5 m; ≥ 50% at least 1 m inside | 43.080 | 64.01 | 29.22 | 78.45 | 47.03 | 62,361 | 162,542 | 424 |
| 5 m; ≥ 50% at least 1.5 m / 2 m inside | 42.979 / 42.982 | | | | | | | 423 |
| 1 m / 2 m / 3 m / 8 m per box; 1 m inside | 43.023 / 42.974 / 42.944 / 43.079 | | | | | | | |
| 5 m; ≥ 30% / 70% at least 1 m inside | 43.128 / 43.037 | | | | | | | |
| **5 m; ≥ 50% at least 1 m inside, after stitching (chosen)** | **43.148** | 63.99 | 29.32 | **78.39** | **47.07** | **63,653** | 161,861 | **419** |
| same after stitching, ≥ 40% / 30% / 20% | 43.148 / 43.089 / 43.089 | | | | | | | |

Requiring tracks to be mostly *inside* the lines removes assistant referees (they walk along the
touchline) and staff; false boxes −42%. Per clip vs the old filter: 7 of 8 up (118576 +1.5,
117093 +1.4), 118578 −0.2.

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Gated tracker, old pitch filter | 39.9 | 60.9 | 26.3 | 73.6 | 44.2 | 485 | 21,100 | 47,865 |
| **+ pitch filter in metres, per track** | **40.3** | **62.1** | 26.2 | **75.8** | **45.0** | 484 | **16,158** | **46,987** |

Per clip: M7 43.37 → **43.90** (track IDs 47 → 38), M9 35.92 → **36.13** (71 → 56). Labelled
players outside the lines that are tracked: M7 33% → 60%, M9 14% → 45%. Radar (M7, first 30 s):
IDs 26 → 24 (22 players + the unlabelled referee + 1). Run name
`rfdetr-medium-tiling-auto-pitchm-ocsort-stitch-colour-gated`.

### 2026-12-03: fine-tuned RF-DETR Medium on SoccerTrack (test split scored once)

First trained model. RF-DETR Medium, starting from the COCO weights, fine-tuned for 30 epochs on
the **6 official training clips**. Settings:
- Every 25th frame, cut into the same 1080 px tiles that detection uses: 6,715 tiles.
- One class, "player" (goalkeepers included). Referees and the ball aren't labelled, so they
  count as background.
- 576 px input, batch 8 × 2.
- Trained on the GPU PC in WSL2 (ROCm 7.2.1): 105 min, 8.1 GB of GPU memory.

The best checkpoint was picked by validation mAP on M2 + M10 (1,200 tiles): epoch 29,
mAP50-95 0.745, mAP50 0.984. Everything else is the current best setup: tiling, pitch filter
in metres per track, OC-SORT + stitching + colours + long gaps, gated tracker. Run folder
`outputs/train/rfdetr-medium-st2` (weights stay on the GPU PC, never committed).

The fine-tuned model's confidence scores are on a different scale, so the person threshold
for tracking (`--person-threshold`) was re-chosen on the **validation clips** (M2 + M10):

| Validation (M2 + M10) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Pretrained COCO model, 0.5 (current best) | 50.04 | 69.85 | 36.03 | 84.27 | 55.35 | 365 | 14,395 | 26,533 |
| Fine-tuned, 0.3 | 56.15 | 79.50 | 39.78 | 94.31 | 62.54 | 434 | 11,404 | 3,104 |
| Fine-tuned, 0.4 | 56.19 | 79.72 | 39.69 | 94.13 | 62.30 | 430 | 11,709 | 3,263 |
| Fine-tuned, 0.5 | 58.78 | 80.70 | 42.89 | 95.63 | 65.20 | 375 | 7,414 | 3,696 |
| Fine-tuned, 0.6 | 60.45 | 81.27 | 45.09 | 96.09 | 67.01 | 314 | 5,800 | 4,145 |
| **Fine-tuned, 0.7 (chosen)** | **62.65** | 81.11 | **48.51** | 96.01 | **70.73** | **248** | 4,260 | 5,973 |
| Fine-tuned, 0.8 | 57.30 | 79.58 | 41.36 | 92.99 | 62.42 | 261 | 2,817 | 15,327 |

Per clip, 0.6 was best on M2 (54.0 vs 52.9) and 0.7 on M10 (71.1 vs 66.3). The combined score
decides.

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Pretrained COCO model (previous best) | 40.3 | 62.1 | 26.2 | 75.8 | 45.0 | 484 | 16,158 | 46,987 |
| **Fine-tuned on SoccerTrack, threshold 0.7** | **45.7** | **70.1** | **30.0** | **85.9** | **51.6** | **398** | **8,228** | **28,346** |

Per clip:
- **M7:** HOTA 43.90 → **47.88**. Track IDs 38 → 42; mostly tracked players 22 → 21.
- **M9:** HOTA 36.13 → **43.32**. Track IDs 56 → 64; mostly tracked players 11 → 15.

Both clips gain mostly in detection (DetA +6 / +11): boxes are tighter, false boxes halve and
misses drop 40%. ID keeping (AssA 26 → 30) is still the weakest part. There are slightly more
track IDs, because more players are now found in the hard far-side areas of M9.

Run name `rfdetr-medium-st2-tiling-auto-pitchm-ocsort-stitch-colour-gated-thr0.7`. The
fine-tuned model detects players only: no ball, no referees.

## 2026-12-04: 60 epochs instead of 30 (resumed): test HOTA 44.5, no gain

Same data, split and settings as the 30-epoch run, resumed from its last checkpoint to epoch 60
(`outputs/train/rfdetr-medium-st2-e60`). Best validation mAP50-95: epoch 53, **0.749** (30-epoch
run: 0.745). Person threshold re-chosen on validation (M2 + M10), test scored once.
Run name `rfdetr-medium-st2e60-tiling-auto-pitchm-ocsort-stitch-colour-gated-thr<X>`.

| Validation (M2 + M10), 60 epochs | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 57.76 | 80.07 | 41.78 | 94.45 | 62.89 | 479 | 11,138 | 2,945 |
| 0.4 | 58.54 | 80.48 | 42.68 | 94.94 | 63.72 | 409 | 9,662 | 3,206 |
| 0.5 | 58.33 | 80.86 | 42.19 | 95.51 | 65.09 | 381 | 7,747 | 3,668 |
| 0.6 | 59.79 | 80.36 | 44.58 | 95.07 | 66.76 | 359 | 8,688 | 3,902 |
| 0.7 | 58.45 | 81.50 | 42.02 | 96.04 | 65.28 | 275 | 4,911 | 5,223 |
| **0.8 (chosen)** | **63.07** | 80.80 | **49.33** | 94.54 | **69.50** | **214** | 3,163 | 10,965 |
| *30 epochs, 0.7 (for comparison)* | *62.65* | *81.11* | *48.51* | *96.01* | *70.73* | *248* | *4,260* | *5,973* |

| Test (M7 + M9) | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| **30 epochs, threshold 0.7 (current best)** | **45.7** | **70.1** | 30.0 | **85.9** | **51.6** | 398 | 8,228 | **28,346** |
| 60 epochs, threshold 0.8 | 44.5 | 64.6 | **30.8** | 78.3 | 50.6 | **323** | **3,800** | 52,861 |

Per clip: M7 47.88 → **51.72**, M9 43.32 → 36.05 (M9 misses: 41,121). The high threshold
drops many real players on M9 (3840×1504, a different camera view from the 4096×1080 validation
clips). The 30-epoch model stays the default: its validation score is within noise of the
60-epoch one, and switching because of the test score would break the tuning rule.

## 2026-12-04: Coach outputs: team split and reliability flags (checked against labels)

`scripts/coach_report.py --gt ...` compares the coach outputs with the labels. Settings were
chosen on the validation clips (M2 + M10), then applied to M7 (test) once. Run:
`rfdetr-medium-st2-tiling-auto-pitchm-ocsort-stitch-colour-gated-thr0.7` (current best).

| Clip | Outfield boxes in the right team | Long tracks passing checks | …of those ≥ 90% one player | Flagged long tracks (≥ 50% on screen) | …of those ≥ 90% one player | Distance error, clean full-length tracks |
|---|---|---|---|---|---|---|
| M2 (val) | 93.1% | 2 | 1 | 16 | 0 | +2.8% (1 track) |
| M10 (val) | 97.5% | 12 | 10 | 8 | 1 | median +0.4%, max 3.6% (9 tracks) |
| **M7 (test)** | **97.1%** | 2 | 1 | 17 | 0 | +0.4% (1 track) |

- Team per box (shirt colour averaged over 3 s) vs one team per track: M2 81.4% → 93.1%,
  M10 88.8% → 97.5%.
- Distance method (1 s smoothing, 0.2 s steps), on training clip 118575's labels: raw
  frame-to-frame sums give a median of 1,239 m per player in 4 min (impossible). With
  smoothing: 1 s 507 m, 2 s 472 m, 3 s 446 m. About ±10% from the method alone.
- When a track really is one player, its distance matches that player's labelled distance
  within a few percent. The problem is tracks that mix players, not the metre conversion.

## 2026-12-04: Ball track vs SoccerTrack's reference ball

Reference: SoccerTrack v2 `ball/` (v1.2), a reconstruction anchored at annotated ball events and
interpolated between them (not a per-frame measurement), aligned to the 4-minute clips by
`scripts/align_ball_reference.py` (`configs/ball-reference/soccertrack-v2.json`). Detections:
pretrained RF-DETR Medium, tiled (`rfdetr-medium-tiling-auto`). Settings chosen on val by
F1@3m, then test scored once. Script: `scripts/evaluate_ball.py`; results in
`outputs/eval/soccertrack-v2/ball/ball-tuned/`.

Columns:
- **shown:** frames where we show a ball.
- **found@3m:** frames with our ball within 3 m of the reference.
- **right@3m:** of the frames where we show a ball, how many are within 3 m.

| Clip | Method | shown % | found@3m % | right@3m % | F1@3m | found@5m % |
|---|---|---|---|---|---|---|
| M2 (val) | most confident ≥ 0.3 | 100.0 | 0.8 | 0.8 | 0.8 | 2.4 |
| M10 (val) | most confident ≥ 0.3 | 100.0 | 6.9 | 6.9 | 6.9 | 14.4 |
| M2 (val) | ball track | 53.4 | 16.9 | 31.7 | 22.1 | 28.8 |
| M10 (val) | ball track | 74.1 | 30.2 | 40.8 | 34.7 | 50.4 |
| **Val combined** | **ball track** | 63.8 | 23.6 | 37.0 | **28.8** | 39.6 |
| M7 (test) | most confident ≥ 0.3 | 84.1 | 3.5 | 4.1 | 3.8 | 8.6 |
| M9 (test) | most confident ≥ 0.3 | 20.2 | 3.9 | 19.2 | 6.5 | 8.3 |
| M7 (test) | ball track | 44.1 | 8.9 | 20.2 | 12.4 | 17.1 |
| M9 (test) | ball track | 23.3 | 5.2 | 22.5 | 8.5 | 11.7 |
| **Test combined** | most confident ≥ 0.3 | 52.1 | 3.7 | 7.1 | 4.8 | 8.5 |
| **Test combined** | **ball track** | 33.7 | **7.1** | **21.0** | **10.6** | **14.4** |

Chosen settings (`BallParams` defaults):
- min_conf 0.45, pitch margin 3 m;
- static spot: a "ball" in > 10% of a 60-s block's frames, in a 20-px cell;
- max speed 40 m/s, max gap 75 frames, min 10 detections per piece, smoothing 5 frames.

Ceiling on val: a non-static candidate ≥ 0.45 is within 3 m in 8.7% (M2) / 10.7% (M10) of
frames, and any candidate ≥ 0.1 in 18.8% / 24.9%.
