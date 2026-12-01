#!/usr/bin/env bash
# Finish phase-0 evaluation once both pilot chains are done (GPUs are fully used by the pilots: 36.6 GB each).
# Phase-0 queues died at 20:01 UTC on 2026-12-01 when /dev/shm (64 MB) filled; measured and twin rows were done.
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
L=/storage/reie/experiments/twin-adapt/phase0/logs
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
while pgrep -f "bash scripts/twin_adapt/run_pilot_chain.sh" > /dev/null; do sleep 120; done
status "Phase 0: resuming the 16 hybrid conditions on both GPUs (pilot chains done)."
CUDA_VISIBLE_DEVICES=0 $PY scripts/twin_adapt/phase0_windows.py eval --device cuda:0 --conditions \
  twin_le_T5 twin_le_T10 twin_le_T15 twin_le_T20 twin_le_T30 twin_le_T50 twin_in_0_5 twin_in_5_10 > $L/eval_r0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/twin_adapt/phase0_windows.py eval --device cuda:0 --conditions \
  twin_in_10_20 twin_in_5_20 twin_in_20_50 meas_in_0_5 meas_in_5_10 meas_in_10_20 meas_in_5_20 meas_in_20_50 > $L/eval_r1.log 2>&1 &
P1=$!
wait $P0 $P1
$PY scripts/twin_adapt/phase0_windows.py table > $L/table.log 2>&1
status "Phase 0: all conditions evaluated; table at phase0/phase0_table.csv."
