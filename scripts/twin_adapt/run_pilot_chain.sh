#!/usr/bin/env bash
# Twin-adapt phase 2 chain for one arm on one GPU:
#   wait for that GPU's phase-0 queue -> train (20 000 steps or 12 h) -> evaluate every checkpoint.
# Usage: bash scripts/twin_adapt/run_pilot_chain.sh <arm: twin|meas> <gpu id> [also-step0]
set -u
ARM=$1
GPU=$2
STEP0=${3:-}
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
TR=/storage/reie/.venv_custom_ssh/bin/torchrun
EXP=/storage/reie/experiments/twin-adapt
RUN=$EXP/pilot-$ARM
LOCKED=/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar
STATUS=$EXP/STATUS.md
cd $REPO

status() {  # prepend one line under the title of STATUS.md
  $PY - "$1" <<'EOF'
import sys
from datetime import datetime, timezone
p = "/storage/reie/experiments/twin-adapt/STATUS.md"
lines = open(p).read().split("\n")
t = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
lines = lines[:2] + [f"- {t} {sys.argv[1]}"] + lines[2:]
open(p, "w").write("\n".join(lines))
EOF
}

while pgrep -f "phase0_windows.py eval --device cuda:$GPU" > /dev/null || pgrep -f "phase0_windows.py eval --conditions .* --device cuda:$GPU" > /dev/null; do
  sleep 60
done

mkdir -p $RUN
status "Phase 2: P-$ARM training started on GPU$GPU (per-GPU batch 2 x 2-step grad accumulation = effective batch 4; 8 epochs x 2500 optimizer steps; cap 12 h)."
CUDA_VISIBLE_DEVICES=$GPU timeout 12h $TR --standalone --nnodes=1 --nproc_per_node=1 train.py \
  -c config/twin-adapt/pilot-$ARM-1gpu.toml -p $RUN -s $LOCKED > $RUN/train.log 2>&1
RC=$?
LAST=$(ls $RUN/ckpt/epoch*.tar 2>/dev/null | sed -E 's/.*epoch([0-9]+)\.tar/\1/' | sort -n | tail -1)
status "Phase 2: P-$ARM training ended (exit $RC; 124 = 12 h cap), last checkpoint epoch${LAST:-none} = step $(( ${LAST:-0} * 2500 ))."

EV="$PY scripts/twin_adapt/eval_ckpt.py"
if [ -n "$STEP0" ]; then
  O=$EXP/pilot-step0/evals
  mkdir -p $O
  CUDA_VISIBLE_DEVICES=$GPU $EV heldout-loss --ckpt $LOCKED --out $O --device cuda:0 > $O.heldout.log 2>&1
  CUDA_VISIBLE_DEVICES=$GPU $EV synth-guard --ckpt $LOCKED --out $O --device cuda:0 > $O.synth.log 2>&1
  CUDA_VISIBLE_DEVICES=$GPU $EV dechorate --subset heldout --ckpt $LOCKED --out $O --device cuda:0 > $O.dech.log 2>&1
  CUDA_VISIBLE_DEVICES=$GPU $EV dechorate --subset all --ckpt $LOCKED --out $O --device cuda:0 > $O.dech_all.log 2>&1
  status "Phase 2: step 0 (locked model) evaluated."
fi
for E in $(seq 1 ${LAST:-0}); do
  O=$RUN/evals/epoch$E
  mkdir -p $O
  CK=$RUN/ckpt/epoch$E.tar
  CUDA_VISIBLE_DEVICES=$GPU $EV heldout-loss --ckpt $CK --out $O --device cuda:0 > $O/heldout.log 2>&1
  CUDA_VISIBLE_DEVICES=$GPU $EV synth-guard --ckpt $CK --out $O --device cuda:0 > $O/synth.log 2>&1
  CUDA_VISIBLE_DEVICES=$GPU $EV dechorate --subset heldout --ckpt $CK --out $O --device cuda:0 > $O/dech.log 2>&1
  status "Phase 2: P-$ARM checkpoint epoch$E (step $((E*2500))) evaluated."
done
if [ -n "${LAST:-}" ]; then
  O=$RUN/evals/epoch$LAST
  CUDA_VISIBLE_DEVICES=$GPU $EV dechorate --subset all --ckpt $RUN/ckpt/epoch$LAST.tar --out $O --device cuda:0 > $O/dech_all.log 2>&1
  status "Phase 2: P-$ARM last checkpoint evaluated on all A0/A1 sources. Chain done."
fi
