# Pitch keypoints without AGPL: options (research only, Phase 1)

> **Note (2026-12-06):** the owner's team doesn't use Veo; inputs will be fixed stadium cameras
> and handheld video. The Veo-specific parts below are kept for reference only.

> Researched 2026-11-30. Nothing here is built yet. Licenses were checked from GitHub LICENSE
> files (`gh api`), model cards, dataset pages and Veo's help centre. Re-check before using any
> of them, because licenses and terms change.

## Why we need this

The radar maps each player's foot point onto a 2D pitch. That needs a **homography** for every
frame: a 3×3 matrix that converts image pixels to pitch coordinates. Four or more image points
whose real pitch positions we know (corners, penalty-box corners, centre-circle points…) are
enough to compute one (`cv2.findHomography`). Veo follow-cam video pans and zooms, so the
homography changes every frame and the landmarks must be found again each time.

The only pitch model we have is Roboflow's `football-pitch-detection.pt` (YOLOv8-pose,
32 landmarks). It's Ultralytics **AGPL-3.0** and trained on data with unclear terms, so we can't
ship it (see `licensing.md`).

## Options

| Option | How it works | License verdict | Pros | Cons |
|---|---|---|---|---|
| **RF-DETR Keypoint** (`RFDETRKeypointPreview`, in rfdetr ≥1.8; we have 1.12.1) | One "pitch" object with K landmarks, the same idea as Roboflow's YOLO-pose model | **Allowed** (Apache-2.0; config field confirmed locally) | Same library and API as our detector. Trains on YOLO-pose folders. Gives per-keypoint confidence (and uncertainty) to weight the homography fit | Only one size (576 px), marked "Preview". Far-side landmarks are tiny at 576 px. Needs labelled pitch data |
| Landmarks as tiny box classes (RF-DETR detection) | 32 classes, each a small box centred on its landmark | **Allowed** (Nano–Large) | Uses our existing detector unchanged | Box centre is a rough keypoint. Left/right landmarks look alike |
| Line segmentation (RF-DETR-Seg) + fitting | Segment named lines, fit lines/ellipses, intersect them into points, then homography | **Allowed** (all Seg sizes Apache-2.0) | Lines stay visible when corners are off-screen. More robust to faded paint than single points | More geometry code. Painted lines from other sports confuse it |
| MMPose / HRNet heatmaps | One heatmap per landmark (what the best research methods use) | **Allowed** (MMPose Apache-2.0, HRNet repos MIT) | Most precise keypoints | MMPose is barely maintained, and mmcv is hard to build on Python 3.12 / Mac / ROCm |
| torchvision Keypoint R-CNN | Classic keypoint model with custom K | **Allowed** (BSD-3) | Mature, simple | Slower; coarse heatmaps |
| **Classical CV** | Green mask, white-line filter, Hough/LSD lines, RANSAC fit to a pitch template. Then **frame-to-frame homography propagation** (feature matching / optical flow on non-player pixels, `cv2.findHomography`) from a few calibrated keyframes | **Allowed** (OpenCV Apache-2.0) | No training data. Any pitch size if the coach enters the dimensions. Works on Veo footage immediately | Hard to tell which line is which on multi-use fields. Drift builds up. Fails on tight zooms with few lines in view |
| No Bells Just Whistles (mguti97) | HRNet keypoints + lines | **Not allowed** (code GPL-2.0, weights unlicensed) | Strong on benchmarks | Broadcast-trained |
| PnLCalib (mguti97) | Points + lines refinement | Code **not allowed** (GPL). Weights **unclear** (CC BY 4.0, but trained on SoccerNet data) | — | Data rule probably fails |
| TVCalib (mm4spa) | Line segmentation + camera-parameter optimisation | Code **allowed** (MIT). Weights **not allowed** (SoccerNet-trained) | The optimiser could sit on top of our own line model | Slow per frame; needs a good starting estimate |
| KpSFR (ericsujw) | Keypoints + temporal tracking | Code **allowed** (MIT). Weights **not allowed** (WorldCup data has no license) | Useful reference for video | — |
| SoccerNet sn-calibration / sn-gamestate, sportsfield_release | Research baselines | **Not allowed** (no license / GPL-3.0 / non-commercial) | — | — |

## Training data

| Dataset | Verdict |
|---|---|
| Roboflow Universe `football-field-detection` (used for the YOLO pitch model) | **Unclear, don't use.** Couldn't verify the license, and it comes from Bundesliga Kaggle competition footage |
| SoccerNet calibration / Game State Reconstruction | **Not allowed** (no license, or GPL-3.0; videos need an NDA; broadcast footage) |
| WorldCup 2014, TS-WorldCup | **Not allowed** (no data license; FIFA broadcast footage) |
| **SoccerTrack v2** | **Allowed for training** (CC BY 4.0 data approved 2026-11-30, with attribution in `attributions.md`); the extra Hugging Face download terms still need checking. It **includes calibration**: per match, 65 hand-annotated pitch↔panorama correspondences plus lens data, from a fixed panoramic camera. **Idea:** cut random virtual pan/zoom crops out of the panorama to get unlimited follow-cam-style training images with exact keypoint labels |

## Veo-specific findings

- **Coaches can't download the panorama.** Veo's help centre ("How to download your Veo
  recordings") says only the follow-cam view can be downloaded, not the panoramic/interactive
  view, the 2D radar or Veo Analytics data. So "the coach calibrates the panorama once" isn't
  possible with exported files.
- Veo cameras can record in **"tactical view"**, a wider shot that still follows the ball,
  but only if the coach asks Veo support to switch it on. More of the pitch is visible in
  every frame, which would make keypoints and homographies much easier. Worth asking pilot
  coaches about in Phase 6.

## Suggested path (for Phase 3)

1. Start with a license-clean classical pipeline: a pitch template from coach-entered
   dimensions, **frame-to-frame homography propagation**, and a few **keyframes where the
   coach clicks 4+ landmarks** in our UI (similar to the jersey-confirmation tool planned for
   Phase 3), with automatic re-anchoring using line detection + RANSAC. This works on Veo
   footage right away, and every confirmed frame becomes a training label.
2. In parallel, train **RF-DETR Keypoint** (Apache-2.0) and/or an RF-DETR-Seg line model on our
   own labels, plus SoccerTrack v2 virtual crops (CC BY 4.0, credited in `attributions.md`). Feed the
   model's per-keypoint confidence into a weighted RANSAC homography fit.

## Decisions needed from the owner (later)

- ~~Add CC BY 4.0 for training data?~~ Decided 2026-11-30: **yes**, with attribution recorded in
  `attributions.md`.
- PnLCalib's CC BY weights trained on SoccerNet: treat as not allowed unless decided otherwise.
