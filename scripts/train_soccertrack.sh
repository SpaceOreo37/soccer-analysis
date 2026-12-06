#!/usr/bin/env bash
# Fine-tune RF-DETR on SoccerTrack v2 (official split) in the WSL training environment.
# Safe to re-run: data prep is skipped if the dataset exists; training resumes from last.ckpt.
#   uv run python scripts/remote_job.py start train-st2 --wsl -- scripts/train_soccertrack.sh [NAME] [EPOCHS] [RESUME_FROM]
# RESUME_FROM (optional): an earlier run's name. Its resume state (last.ckpt) and best checkpoints
# are copied into the new run folder first, so training continues there up to EPOCHS in total and
# the earlier run's folder is left untouched. RF-DETR's default "step" schedule keeps the learning
# rate constant until epoch 100, so resuming 30 -> 60 trains like one 60-epoch run.
set -euo pipefail
NAME=${1:-rfdetr-medium-st2}
EPOCHS=${2:-30}
RESUME_FROM=${3:-}
MOT=/root/st2-mot                       # -> $WIN_REPO/data/soccertrack-v2/mot (the Windows clone's data)
DATA=data/soccertrack-v2/coco-tiles     # in WSL's own disk (fast reads during training)
OUT=outputs/train/$NAME
[ -e "$MOT" ] || ln -sfn "${WIN_REPO:?WIN_REPO not set: start this through remote_job.py --wsl}/data/soccertrack-v2/mot" "$MOT"
if [ ! -f "$DATA/meta.json" ]; then
  rm -rf "$DATA"
  echo "== data prep $(date -Is)"
  .venv/bin/python -u scripts/prepare_detection_data.py --gt-dir "$MOT" --every 25 --out "$DATA"
fi
if [ -n "$RESUME_FROM" ] && [ ! -f "$OUT/last.ckpt" ]; then
  SRC=outputs/train/$RESUME_FROM
  [ -f "$SRC/last.ckpt" ] || { echo "no $SRC/last.ckpt to resume from" >&2; exit 1; }
  mkdir -p "$OUT"
  cp "$SRC"/{last.ckpt,checkpoint_best_total.pth,checkpoint_best_ema.pth,last_ema.pth,metrics.csv} "$OUT"/
  echo "== copied resume state from $SRC"
fi
resume=""
[ -f "$OUT/last.ckpt" ] && resume="--resume" && echo "== resuming from $OUT/last.ckpt"
echo "== training $(date -Is)"
.venv/bin/python -u scripts/train_detector.py --dataset "$DATA" --out "$OUT" --size medium --epochs "$EPOCHS" \
  --batch-size 8 --grad-accum 2 --num-workers 6 --checkpoint-interval 5 $resume
echo "== done $(date -Is)"
