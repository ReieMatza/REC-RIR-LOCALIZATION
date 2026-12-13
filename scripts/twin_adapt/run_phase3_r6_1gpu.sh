#!/usr/bin/env bash
# R6 on ONE GPU (worker 4, 2026-12-13: one RTX 6000 Ada 48 GB). Same recipe and flags as run_phase3_r6.sh; the only
# changes: every remaining fold runs on GPU 0, one after the other (folds 2,4,6 into the -g0 folder, then 3,5 into
# the -g1 folder, keeping the folder layout of folds 0 and 1). --resume skips folds 0/1 (summary + preds exist).
# Usage: bash scripts/twin_adapt/run_phase3_r6_1gpu.sh
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
OUT=/storage/reie/experiments/twin-adapt/phase3-source-holdout
cd $REPO
status() {
  $PY - "$1" <<'EOF'
import sys
from datetime import datetime, timezone
p = "/storage/reie/REC-RIR-LOCALIZATION/reports/twin-adapt/STATUS.md"
lines = open(p).read().split("\n")
t = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
open(p, "w").write("\n".join(lines[:2] + [f"- {t} {sys.argv[1]}"] + lines[2:]))
EOF
}
run_folds() {  # $1 folds  $2 exp suffix
  echo "=== $(date -u +%FT%TZ) R6 resume folds $1 on GPU 0 (one-GPU run) ===" >> ${OUT}-$2/run.log
  WANDB_API_KEY="$(sed -n "s/^WANDB_API_KEY=//p" /storage/reie/.WANDB_KEY | head -n1 | tr -d "\"' \r")" CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 $PY -u scripts/train_but_loso.py \
    --exp ${OUT}-$2 \
    --checkpoint /storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar \
    --config config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml \
    --dataset-root /storage/reie/data/dechorate-arr01 --dataset-tag dechorate \
    --split source --folds $1 --freeze heads --epochs 8 --batch 8 --lr 1e-4 --seed 42 \
    --num-workers 0 --eval-workers 2 \
    --train-speech config/reie_train_speech_local256.txt \
    --eval-speech config/reie_validation_speech_local.txt \
    --noise config/reie_train_noise_8s_local.txt \
    --wandb-mode online --wandb-group r6-phase3 --resume --run-name r6-phase3-$2 >> ${OUT}-$2/run.log 2>&1
  rc=$?
  echo "=== $(date -u +%FT%TZ) exit $rc ===" >> ${OUT}-$2/run.log
}
run_folds 0,2,4,6 g0
run_folds 1,3,5 g1
N=$(ls ${OUT}-g0/fold_0[0246]_S*/summary.json ${OUT}-g1/fold_0[135]_S*/summary.json 2>/dev/null | wc -l)
if [ "$N" = 7 ]; then
  status "R6 (twin-adapt phase 3): all 7 folds have summary.json (see ${OUT}-g0, ${OUT}-g1); report next."
else
  status "R6 (twin-adapt phase 3): BLOCKED, only $N of 7 folds have summary.json after the run (see ${OUT}-g0/run.log, ${OUT}-g1/run.log)."
fi
