#!/usr/bin/env bash
# R6 = twin-adapt phase 3, remaining folds (2,4,6 on GPU0; 3,5 on GPU1). Same recipe as run_phase3.sh, with W&B on
# (group r6-phase3). Waits for the given PIDs (the data-limit queue worker of each GPU) before using that GPU.
# The interrupted, empty fold folders 2 and 3 are renamed aside (never deleted). --resume skips folds 0 and 1
# (summary + preds exist) but re-scores their zero-shot, so the pooled summary covers all 7 folds.
# Usage: bash scripts/twin_adapt/run_phase3_r6.sh <pid_gpu0> <pid_gpu1>   (pass 0 0 to start at once)
# The key file holds a line WANDB_API_KEY=<key>; only the value is exported (never printed).
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
OUT=/storage/reie/experiments/twin-adapt/phase3-source-holdout
STAMP=interrupted_20261202
cd $REPO
# Worker 3: a task-4 queue worker restarted by the watchdog is not a child of the chain; wait for it before using the GPUs.
for f in /storage/reie/experiments/worker3/queue6_gpu*.restarted_pid; do
  [ -f "$f" ] && while kill -0 "$(cat $f)" 2>/dev/null; do sleep 60; done
done
for d in ${OUT}-g0/fold_02_S2 ${OUT}-g1/fold_03_S3; do
  [ -d "$d" ] && [ ! -e "${d}_${STAMP}" ] && mv "$d" "${d}_${STAMP}"
done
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
run_folds() {  # $1 gpu  $2 folds  $3 exp suffix  $4 pid to wait for
  while [ "$4" != 0 ] && kill -0 "$4" 2>/dev/null; do sleep 60; done
  echo "=== $(date -u +%FT%TZ) R6 resume folds $2 on GPU $1 ===" >> ${OUT}-$3/run.log
  WANDB_API_KEY="$(sed -n "s/^WANDB_API_KEY=//p" /storage/reie/.WANDB_KEY | head -n1 | tr -d "\"' \r")" CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1 $PY -u scripts/train_but_loso.py \
    --exp ${OUT}-$3 \
    --checkpoint /storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar \
    --config config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml \
    --dataset-root /storage/reie/data/dechorate-arr01 --dataset-tag dechorate \
    --split source --folds $2 --freeze heads --epochs 8 --batch 8 --lr 1e-4 --seed 42 \
    --num-workers 0 --eval-workers 2 \
    --train-speech config/reie_train_speech_local256.txt \
    --eval-speech config/reie_validation_speech_local.txt \
    --noise config/reie_train_noise_8s_local.txt \
    --wandb-mode online --wandb-group r6-phase3 --resume --run-name r6-phase3-$3 >> ${OUT}-$3/run.log 2>&1
  rc=$?
  echo "=== $(date -u +%FT%TZ) exit $rc ===" >> ${OUT}-$3/run.log
}
run_folds 0 0,2,4,6 g0 "$1" &
P0=$!
run_folds 1 1,3,5 g1 "$2" &
P1=$!
wait $P0 $P1
# Report only what is on disk: a fold is finished when its summary.json exists (the 2026-12-11 03:49Z line was wrong).
N=$(ls ${OUT}-g0/fold_0[0246]_S*/summary.json ${OUT}-g1/fold_0[135]_S*/summary.json 2>/dev/null | wc -l)
if [ "$N" = 7 ]; then
  status "R6 (twin-adapt phase 3): all 7 folds have summary.json (see ${OUT}-g0, ${OUT}-g1); report next."
else
  status "R6 (twin-adapt phase 3): BLOCKED, only $N of 7 folds have summary.json after the run (see ${OUT}-g0/run.log, ${OUT}-g1/run.log)."
fi
