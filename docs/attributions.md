# Attributions

Training data under **CC BY 4.0** is allowed (decided 2026-11-30), on one condition: we
**credit the source**. CC BY 4.0 requires that anyone sharing the material, or something
adapted from it, gives appropriate credit, links to the license, and says whether changes were
made. Model weights trained on such data count as adapted material for this purpose, so this
file must ship with any weights we release, and the README must link to it.

**Rule:** add an entry here *before* a CC BY dataset is used for training. Each entry needs: the
dataset's name, creators, source URL, license (with link), any extra terms accepted on
download, what we used it for, and what we changed.

## Datasets

### SoccerTrack v2 (status: evaluation since 2026-11-30; **training since 2026-12-03**)

- **Name / version:** SoccerTrack v2, release **v1.2** (Hugging Face dataset card).
- **Creators:** Atom Scott et al., *SoccerTrack v2: A Full-Pitch Panoramic Video Dataset
  for Game State Reconstruction and Ball Action Spotting* (arXiv:2508.01802). Ten
  university-level matches recorded by fixed panoramic cameras.
- **Source:** https://huggingface.co/datasets/atomscott/soccertrack-v2 (code, loaders and
  evaluation tools: https://github.com/AtomScott/SoccerTrack-v2)
- **License:** **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), per the dataset
  card's `license: cc-by-4.0` and its License section. Code repository: MIT.
- **Terms as stated by the dataset card (read 2026-11-30):** "CC BY 4.0. The release is
  pseudonymised: players are identified by jersey numbers and integer identifiers, and no
  personal names are included. Please cite the SoccerTrack v2 paper (in submission; citation
  to be added) when publishing results."
- **Access gate:** Hugging Face "auto" gate: access is granted automatically after the account
  agrees to share its contact information with the dataset authors. No extra license terms
  are shown beyond CC BY 4.0. Downloaded with a read-only token stored only on the GPU PC.
- **What we use:** the `mot/` folder only: 10 four-minute clips (mostly 4096x1080; two at 3840 wide, 25 fps) and their
  bounding-box ground truth (`frame,id,x,y,w,h,-1,-1,-1,-1`, 22 players incl. goalkeepers per
  frame, no ball, no referees). `mot/README.md` says the ground truth comes from the
  SoccerTrack Challenge 2025 organisers (MMSports 2025).
- **Also used since 2026-12-04 (evaluation only): `ball/`** for the 2 validation and 2 test
  matches (117093, 132877, 128057, 132831; 8 files, about 1 MB, revision v1.2), same CC BY 4.0
  license, re-checked on the dataset card 2026-12-04. The card describes it as a reconstruction
  anchored at annotated ball events and interpolated between them (clamped to the pitch in
  132831 and 132877). We use it to score our ball track; we don't train on it.
- **Use:** evaluation of our detector + tracker (Phase 1 "before training" baseline), and since
  2026-12-03 **training**: RF-DETR Medium was fine-tuned on tiles cut from the 6 training clips
  (117092, 118575, 118576, 118577, 118578, 128058), with the 2 validation clips (117093, 132877)
  used to pick the checkpoint. The test clips (128057, 132831) were never trained on.
  **Any weights trained on this data must ship with this file** (CC BY 4.0 attribution) and
  cite the paper (arXiv:2508.01802). The weights are not committed or published yet.
- **Changes we make:** for scoring, copies of the ground-truth files are cut to the frames we
  processed, and the empty class/confidence columns (`-1`) are set to 1 so that every labelled
  box is scored. The original files are not modified or redistributed.
  We also use the small per-clip calibration files from `raw/` (`<seq>_keypoints.json`,
  `_homography.npy`, `_padding_info.csv`, `_camera_intrinsics.npz`; not the videos or the large
  distortion maps). **Pitch outlines** in `configs/pitch/soccertrack-v2/` are derived from the
  annotated pitch keypoints (coordinates only); `configs/pitch/soccertrack-v2-hand/` holds our
  own hand-marked outlines for two clips. **Pitch calibrations** in `configs/calib/soccertrack-v2/`
  (2026-12-02) copy the keypoint coordinates (image pixel <-> pitch metres) and the fisheye lens
  parameters (K, D, Knew from `_camera_intrinsics.npz`); we fit our own mapping from them.
- **Citation:** cite the SoccerTrack v2 paper (arXiv:2508.01802; final citation "to be added"
  by the authors) when publishing results.
