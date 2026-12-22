#!/bin/bash
# QUEUE 25 driver: wait until the L-full queue (QUEUE 22) reports "chain done", then run the K queue and its watchdog.
cd /storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
KD=/storage/reie/experiments/id-distill/k; mkdir -p $KD/watchdog
until grep -q "chain done" /storage/reie/experiments/id-distill/lfull/watchdog/chain.log; do sleep 120; done
echo "$(date -u +%Y-%m-%dT%H:%MZ) L-full chain done; K starts" >> $KD/watchdog/chain.log
PYTHONUNBUFFERED=1 E1_GPUS="0 1" $PY scripts/positions/k.py queue >> $KD/watchdog/chain.log 2>&1 &
echo $! > $KD/watchdog/chain.pid
E1_WATCH_ROOT=$KD PYTHONUNBUFFERED=1 $PY scripts/id_distill/e1_watchdog.py >> $KD/watchdog/watchdog.out 2>&1 &
wait
