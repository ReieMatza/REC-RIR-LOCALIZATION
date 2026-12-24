#!/bin/bash
# QUEUE 25 driver, one GPU: the K queue and its watchdog, nothing else (it neither waits for L-full nor starts it).
cd /storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
KD=/storage/reie/experiments/id-distill/k; mkdir -p $KD/watchdog
echo "$(date -u +%Y-%m-%dT%H:%MZ) K starts on $(hostname)" >> $KD/watchdog/chain.log
PYTHONUNBUFFERED=1 E1_GPUS="0" $PY scripts/positions/k.py queue >> $KD/watchdog/chain.log 2>&1 &
echo $! > $KD/watchdog/chain.pid
E1_WATCH_ROOT=$KD PYTHONUNBUFFERED=1 $PY scripts/id_distill/e1_watchdog.py >> $KD/watchdog/watchdog.out 2>&1 &
wait
