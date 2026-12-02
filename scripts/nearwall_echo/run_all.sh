#!/usr/bin/env bash
# Near-wall echo test: evaluations alongside twin-adapt phase 3 (phase 3 uses ~4.4 GB/GPU, no dataloader workers).
set -u
cd /storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
S=scripts/nearwall_echo/nearwall_echo.py
L=/storage/reie/experiments/nearwall-echo/logs
mkdir -p $L
$PY $S part2a > $L/part2a.log 2>&1
$PY $S part2c-build > $L/part2c_build.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY $S part1-eval --conds E1 E1-fixed E1-control E4 > $L/eval_g0.log 2>&1 &
P0=$!
( CUDA_VISIBLE_DEVICES=1 $PY $S part1-eval --conds E5 E2 E3 > $L/eval_g1.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY $S part2b > $L/part2b.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY $S part2c-eval > $L/part2c_eval.log 2>&1 ) &
P1=$!
wait $P0 $P1
$PY $S report > $L/report.log 2>&1
$PY $S spotcheck > $L/spotcheck.log 2>&1
echo done > $L/ALL_DONE
