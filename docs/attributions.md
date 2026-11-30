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

### SoccerTrack v2 (status: planned, not downloaded yet)

- **Creators:** Atom Scott et al., *SoccerTrack v2: A Full-Pitch Panoramic Video Dataset
  for Game State Reconstruction and Ball Action Spotting* (arXiv:2508.01802)
- **Source:** https://huggingface.co/datasets/atomscott/soccertrack-v2 ·
  https://atomscott.github.io/SoccerTrack-v2/
- **License:** CC BY 4.0 (videos and annotations), https://creativecommons.org/licenses/by/4.0/
  (code: MIT)
- **Extra terms:** Hugging Face requires agreeing to share contact information before
  download. These terms must still be read and recorded here (Phase 1 task) before use.
- **Planned use:** evaluation (Phase 1); training player/ball detectors and pitch-keypoint
  models, possibly using virtual pan/zoom crops cut from the panoramic video (see
  `pitch-keypoints.md`).
- **Changes:** to be recorded when used (e.g. "cropped and resized frames; converted labels
  to YOLO-pose format").
- **Citation:** the authors ask that the technical report be cited when publishing results.
