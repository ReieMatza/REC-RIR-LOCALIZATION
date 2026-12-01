#!/usr/bin/env bash
# Twin-adapt phase 3: heads-only few-shot fine-tuning of the LOCKED model on dEchorate A0/A1, source-holdout
# folds (each of the 7 sources held out once). Recipe as A6 (paper): 8 epochs, lr 1e-4, heads only, batch 8,
# seed 42, local speech/noise lists. The array-holdout split already exists (a6-dechorate-array-s2033).
# Runs after the phase-0 resume script; folds split over both GPUs; --resume makes it restartable.
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
OUT=/storage/reie/experiments/twin-adapt/phase3-source-holdout
cd $REPO
status() {
  $PY - "$1" <<'EOF'
import sys
from datetime import datetime, timezone
p = "/storage/reie/experiments/twin-adapt/STATUS.md"
lines = open(p).read().split("\n")
t = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
open(p, "w").write("\n".join(lines[:2] + [f"- {t} {sys.argv[1]}"] + lines[2:]))
EOF
}
while pgrep -f "bash scripts/twin_adapt/run_phase0_after_pilot.sh" > /dev/null; do sleep 120; done
status "Phase 3: source-holdout heads-only few-shot started (folds 0,2,4,6 on GPU0; 1,3,5 on GPU1)."
run_folds() {  # $1 gpu  $2 folds  $3 exp suffix
  mkdir -p ${OUT}-$3
  CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1 $PY -u scripts/train_but_loso.py \
    --exp ${OUT}-$3 \
    --checkpoint /storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar \
    --config config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml \
    --dataset-root /storage/reie/data/dechorate-arr01 --dataset-tag dechorate \
    --split source --folds $2 --freeze heads --epochs 8 --batch 8 --lr 1e-4 --seed 42 \
    --num-workers 0 --eval-workers 2 \
    --train-speech config/reie_train_speech_local256.txt \
    --eval-speech config/reie_validation_speech_local.txt \
    --noise config/reie_train_noise_8s_local.txt \
    --wandb-mode disabled --resume --run-name twin-adapt-phase3-source-$3 > ${OUT}-$3/run.log 2>&1
}
run_folds 0 0,2,4,6 g0 &
P0=$!
run_folds 1 1,3,5 g1 &
P1=$!
wait $P0 $P1
status "Phase 3: source-holdout folds finished (see ${OUT}-g0, ${OUT}-g1)."
