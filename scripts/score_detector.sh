#!/usr/bin/env bash
# Score a fine-tuned detector on SoccerTrack v2 the same way every time (in WSL on the GPU worker):
#   1. validation clips (M2 + M10): detect once, then try person thresholds 0.3-0.8 for tracking;
#   2. pick the threshold with the best combined validation HOTA;
#   3. score the test clips (M7 + M9) ONCE with that threshold.
# Writes outputs/train/<NAME>/score_summary.json and copies results + the best checkpoint to
# $WIN_REPO/outputs/ = the Windows repo clone (fetchable with remote_job.py; WIN_REPO is set by wsl_job.sh).
#   scripts/score_detector.sh NAME TAG      e.g. rfdetr-medium-st2-e60 st2e60
set -euo pipefail
NAME=$1; TAG=$2
W=outputs/train/$NAME/checkpoint_best_total.pth
MOT=/root/st2-mot
[ -f "$W" ] || { echo "missing $W" >&2; exit 1; }
COMMON=(--gt-dir "$MOT" --frame-base 0 --pitch-dir configs/pitch/soccertrack-v2 --calib-dir configs/calib/soccertrack-v2
        --weights "$W" --weights-tag "$TAG" --colour-min-conf 0.3 --device cuda)
RUN=rfdetr-medium-$TAG-tiling-auto-pitchm-ocsort-stitch-colour-gated
for t in 0.3 0.4 0.5 0.6 0.7 0.8; do
  echo "== val, person threshold $t $(date -Is)"
  .venv/bin/python -u scripts/evaluate_mot.py "${COMMON[@]}" --sequences 117093,132877 --tag val --person-threshold $t | grep -aE "^(117093|132877|COMBINED)"
done
BEST=$(.venv/bin/python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
scores = {}
for t in ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8"):
    r = json.loads(Path(f"outputs/eval/soccertrack-v2/{sys.argv[1]}-thr{t}/results-val.json").read_text())
    scores[t] = r["aggregate"]["HOTA"]["HOTA"]
print(max(scores, key=scores.get))
PY
)
echo "== chosen on validation: person threshold $BEST"
echo "== test (once) $(date -Is)"
.venv/bin/python -u scripts/evaluate_mot.py "${COMMON[@]}" --sequences 128057,132831 --tag test --person-threshold "$BEST" | grep -aE "^(128057|132831|COMBINED)"
.venv/bin/python - "$RUN" "$BEST" "outputs/train/$NAME/score_summary.json" <<'PY'
import json, sys
from pathlib import Path
run, best, out = sys.argv[1:]
def agg(tag, t):
    a = json.loads(Path(f"outputs/eval/soccertrack-v2/{run}-thr{t}/results-{tag}.json").read_text())["aggregate"]
    return {"HOTA": a["HOTA"]["HOTA"], "DetA": a["HOTA"]["DetA"], "AssA": a["HOTA"]["AssA"],
            "MOTA": a["CLEAR"]["MOTA"], "IDF1": a["Identity"]["IDF1"]}
summary = {"run": run, "threshold": float(best),
           "val": {t: agg("val", t) for t in ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8")},
           "test": agg("test", best)}
Path(out).write_text(json.dumps(summary, indent=2))
print(json.dumps(summary["test"]))
PY
D=${WIN_REPO:?WIN_REPO not set: start this through remote_job.py --wsl}/outputs
mkdir -p "$D/train/$NAME"
cp outputs/train/$NAME/{checkpoint_best_total.pth,score_summary.json,train_run.json} "$D/train/$NAME/" 2>/dev/null || true
cp outputs/train/$NAME/metrics.csv "$D/train/$NAME/" 2>/dev/null || true
for r in outputs/eval/soccertrack-v2/$RUN*; do mkdir -p "$D/eval/soccertrack-v2/$(basename $r)"; cp $r/results-* $r/config-* "$D/eval/soccertrack-v2/$(basename $r)/" 2>/dev/null || true; done
echo "== scoring done $(date -Is)"
