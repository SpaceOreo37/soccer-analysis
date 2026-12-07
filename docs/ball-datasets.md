# Research: ball datasets for training a ball class (2026-12-04, nothing downloaded)

Why: the pretrained RF-DETR (COCO "sports ball") rarely finds the ball in panoramas (about 11 px
wide in 4096 px). SoccerTrack v2's ball track is reconstructed from events, not measured, so it
can't serve as training boxes. A ball class needs real ball **boxes** whose license allows training
and releasing weights. Our rules: CC0, CC BY 4.0 (with attribution), or permissive code
licenses. No NC, ND, SA, GPL/LGPL/AGPL, NDA-gated or "research only" terms, and no unknown
licenses.

**Footage type matters.** (Updated 2026-12-06: the team doesn't use Veo; inputs will be fixed
stadium cameras and handheld video.) Handheld video that follows play looks like TV broadcast:
one camera that pans and zooms, so the ball is bigger. Fixed stadium cameras are closer to
panoramas or wide views. On the earlier 20 s broadcast clip the
pretrained model reported a ball in 67-75% of frames.

## Summary

| Dataset | License (as stated) | Fits our rules? | Footage | Ball labels |
|---|---|---|---|---|
| [football-ball-detection](https://huggingface.co/datasets/martinjolif/football-ball-detection) (Hugging Face) | CC BY 4.0 | **Unclear: label OK, footage rights unknown.** It comes from a Roboflow Universe project (`football-project-pifbc`); the original video source isn't stated | **Broadcast-like** (stadium match, camera near the halfway line) | Boxes; 1,237 images |
| [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) (Roboflow, used by Roboflow's `sports` example) | CC BY 4.0 (shown on forks; the original page was blocked to our reader) | **Unclear / probably not.** The images come from the Kaggle DFL Bundesliga Data Shootout videos, and we already treat those as "don't redistribute" (`docs/licensing.md`). A CC BY label on a fork can't license someone else's broadcast footage | **Broadcast** (Bundesliga) | Boxes: ball, player, goalkeeper, referee |
| [PBDet-Soccer](https://datasetcatalog.nlm.nih.gov/dataset?q=0003235393) (Zenodo 10.5281/zenodo.21821917, 2026) | CC BY 4.0 (per the NLM catalog listing) | **Promising, verify:** read the Zenodo record for the license and where the 11,800 "match images" come from | Not stated (to check) | Boxes (YOLO format), player + ball; 11,800 images |
| [SoccerTrack v1](https://cs.paperswithcode.com/dataset/soccertrack-dataset) (Atom Scott et al., 2022) | Dataset license **not found**. The GitHub repo shows GPL-3.0 (that may be the code only); one search summary said LGPL-3.0 | **Unclear, probably not** | **Panoramic**: 8K fisheye wide view + 4K drone; university players | Ball boxes, semi-automatic (from GNSS) |
| [TeamTrack](https://atomscott.github.io/TeamTrack/) (2024) | Dataset license **not stated**; the website itself is CC BY-SA 4.0 | **Unclear**; no ball class mentioned | **Panoramic** fisheye + drone | Players only (as far as stated) |
| [SoccerSum](https://zenodo.org/records/10612084) (Simula, Eliteserien) | CC BY-NC-ND 4.0 | **No** (non-commercial, no derivatives) | Professional league video | Ball among 8 classes; 750 frames |
| [SoccerNet](https://www.soccer-net.org/data) (incl. ball action, v3 / v3D ball boxes) | NDA for videos and images | **No** (NDA-gated) | **Broadcast**, professional | Ball actions; ball boxes in v3 replays |
| [OpenSportsBall bench](https://huggingface.co/datasets/OpenSportsBall/bench) | Custom terms, "not under an open licence"; no redistribution | **No** | Amateur, two phones (stitched, broadcast-style output) | Ball positions |
| [Dryad sport-ball dataset](https://datadryad.org/dataset/doi:10.5061/dryad.3bk3j9m13) (2026) | README: videos CC BY-NC-ND 4.0 | **No** (frames from online/competition videos, NC-ND) | Not stated | Boxes, 3 sports |
| [SoccerDB](https://arxiv.org/html/1912.04465v3) | CC BY-NC-SA 4.0 | **No** | Broadcast | Boxes |
| [infactory-ai/ball-tracking](https://huggingface.co/datasets/infactory-ai/ball-tracking) | CC BY-NC 4.0 | **No** | Professional broadcast | Ball track |
| ISSIA-CNR (+ newer ball labels, Tarashima et al. BMVC 2023) | Not found | **Unclear** | Fixed cameras (6 synchronised) | Ball points/boxes |
| [Open Images V7](https://www.github.com/openimages/dataset/blob/main/READMEV2.md) "Football" | Annotations CC BY 4.0; images listed as CC BY 2.0 (Flickr, no warranty per image) | Labels yes; images per-image | **Photos**, mostly close-ups, not match footage | Boxes |
| SoccerTrack v2 `ball/` (already have) | CC BY 4.0 | Yes, but **reconstructed**, not boxes | Panoramic | Pitch positions, interpolated |

## Takeaways

- **Nothing is clearly usable yet.** The cleanest candidates are **PBDet-Soccer** (CC BY 4.0
  stated; footage source and type still to check) and **martinjolif/football-ball-detection**
  (CC BY 4.0, broadcast-like; its upstream footage rights are unknown).
- **Many "CC BY 4.0" Roboflow datasets** are frames from professional TV broadcasts (often the
  Kaggle DFL Bundesliga videos). The uploader's license label doesn't give rights to the
  footage itself. Treat these as unclear and ask the owner before using any.
- **For handheld (following) video,** the broadcast-like sets are the right look; for fixed
  stadium cameras, the wide/panoramic ones. The panoramic ones
  (SoccerTrack v1, TeamTrack, ISSIA) match SoccerTrack v2 but not our target product.
- **Cleanest long-term option:** label the ball ourselves on the team's own footage we have rights to
  (with the team's and parents' consent, since players are minors). Our own labels have no
  license questions.

Sources read 2026-12-04 (web search + a page reader): the links above, plus
[SoccerTrack v1 paper](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Scott_SoccerTrack_A_Dataset_and_Tracking_Algorithm_for_Soccer_With_Fish-Eye_CVPRW_2022_paper.pdf),
[TeamTrack paper](https://arxiv.org/abs/2404.13868),
[Simula SoccerSum page](https://datasets.simula.no/soccersum/),
[Roboflow fork listing CC BY 4.0](https://universe.roboflow.com/youtubetutorial/football-players-gjnlh).
Pages our reader couldn't open: the Kaggle pages (SoccerTrack v1, TeamTrack, DFL rules), the
original Roboflow project, the PBDet Zenodo record.
