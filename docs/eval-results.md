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

## SoccerTrack v2 `mot/` (10 × 4-min panoramic clips, 4096×1080, 25 fps)

Data: SoccerTrack v2 v1.2 (CC BY 4.0; see `attributions.md`). Ground truth: all 22 players
(incl. goalkeepers) in every frame; **no ball, no referees**. Splits from the SoccerTrack
Challenge 2025: test M7 (128057) + M9 (132831), validation M2 (117093) + M10 (132877), train the
other six.

### 2026-11-30: baseline "before training": RF-DETR Medium (pretrained COCO) + ByteTrack

Settings: RF-DETR Medium (576 px input), person threshold 0.5, ByteTrack (`trackers`,
lost_track_buffer 30, activation 0.5), duplicate-box removal IoU 0.7. Run on gladiator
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
(`tiling.py`). Run as a background job on gladiator: 2 clips, 11,952 frames in 24 min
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
  camera one polygon per match, for Veo a per-frame homography in Phase 3).
- Recognise referees (team/role classification).
- Improve tracking (re-ID / longer track memory).
