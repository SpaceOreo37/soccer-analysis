#!/usr/bin/env bash
# One background job: (resume-)train, then score (validation threshold sweep, then test once).
#   uv run python scripts/remote_job.py start train-e60 --wsl --no-pull -- \
#       scripts/train_and_score.sh rfdetr-medium-st2-e60 60 st2e60 rfdetr-medium-st2
set -euo pipefail
NAME=$1; EPOCHS=$2; TAG=$3; RESUME_FROM=${4:-}
bash scripts/train_soccertrack.sh "$NAME" "$EPOCHS" $RESUME_FROM 2>&1 | tee "outputs/train/${NAME}.train.log"
grep -a -c "Best EMA metric improved" "outputs/train/${NAME}.train.log" > /dev/null \
  && echo "== new best epoch(s) in this run: $(tr '\r' '\n' < outputs/train/${NAME}.train.log | grep -a 'Best EMA metric improved' | sed -E 's/.*(Best EMA)/\1/' | sort -u | tail -1)" \
  || echo "== no epoch beat the starting checkpoint: the best is still the resumed one"
bash scripts/score_detector.sh "$NAME" "$TAG"
echo "== all done $(date -Is)"
