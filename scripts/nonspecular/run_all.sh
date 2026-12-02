#!/usr/bin/env bash
# Non-specular test pipeline, alongside twin-adapt phase 3.
set -u
cd /storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
S=scripts/nonspecular/nonspecular.py
L=/storage/reie/experiments/nonspecular/logs
mkdir -p $L
$PY $S part1-build > $L/part1_build.log 2>&1 || exit 1
$PY $S part2-build > $L/part2_build.log 2>&1 || exit 1
CUDA_VISIBLE_DEVICES=0 $PY $S part1-eval --conds C1_W5 C2_W5 C2-noise_W5 C4_W5 R-meas_W10 > $L/eval_g0.log 2>&1 &
P0=$!
( CUDA_VISIBLE_DEVICES=1 $PY $S part2-eval > $L/part2_eval.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY $S part1-eval --conds C1_W10 C2_W10 C2-noise_W10 C4_W10 > $L/eval_g1.log 2>&1 ) &
P1=$!
wait $P0 $P1
$PY $S report > $L/report.log 2>&1
$PY $S spotcheck > $L/spotcheck.log 2>&1
echo done > $L/ALL_DONE
