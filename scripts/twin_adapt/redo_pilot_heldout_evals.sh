#!/usr/bin/env bash
# Redo the dEchorate held-out (S3+S7) evaluations of the pilot: the first run failed for every checkpoint
# because the subset tree used directory symlinks, which Path.rglob does not follow (fixed in eval_ckpt.subset_tree).
# GPU1: step 0 + P-meas epochs 1..8 now; GPU0: P-twin epochs 1..8 after the P-twin chain ends.
# Then relaunch the queue (G2 -> phase 4 if pass -> phase 0 -> phase 3).
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
EXP=/storage/reie/experiments/twin-adapt
LOCKED=/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar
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
ev() {  # gpu ckpt outdir
  rm -rf $3/dechorate_heldout_normal $3/dechorate_heldout_shuffle
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/twin_adapt/eval_ckpt.py dechorate --subset heldout --ckpt $2 --out $3 \
    --device cuda:0 > $3/dech_heldout_redo.log 2>&1 || status "Phase 2 redo: held-out eval FAILED for $2"
}
status "Phase 2: held-out S3+S7 dEchorate evals failed for all checkpoints (symlinked subset tree not walked by rglob); fixed, re-running all 17."
(
  ev 1 $LOCKED $EXP/pilot-step0/evals
  for E in 1 2 3 4 5 6 7 8; do ev 1 $EXP/pilot-meas/ckpt/epoch$E.tar $EXP/pilot-meas/evals/epoch$E; done
) &
P1=$!
(
  while pgrep -f "bash scripts/twin_adapt/run_pilot_chain.sh" > /dev/null; do sleep 60; done
  for E in 1 2 3 4 5 6 7 8; do ev 0 $EXP/pilot-twin/ckpt/epoch$E.tar $EXP/pilot-twin/evals/epoch$E; done
) &
P0=$!
wait $P0 $P1
status "Phase 2: held-out S3+S7 evals redone for step 0 and all 16 pilot checkpoints."
setsid nohup bash scripts/twin_adapt/run_phase0_after_pilot.sh > $EXP/phase0/logs/after_pilot.log 2>&1 < /dev/null &
sleep 5
setsid nohup bash scripts/twin_adapt/run_phase3.sh > $EXP/phase3.log 2>&1 < /dev/null &
