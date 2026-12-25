#!/bin/bash
# QUEUE 25c then 25b, one GPU: L-more (12 runs), its report and STATUS summary, then the rest of L-full; last, the TG values of K-more on G2 (QUEUE 25a).
# A training already marked DONE is not repeated, so the script can be started again after an interruption.
cd /storage/reie/REC-RIR-LOCALIZATION
export E1_GPUS="0" PYTHONUNBUFFERED=1
PY=/storage/reie/.venv_custom_ssh/bin/python; X=/storage/reie/experiments/id-distill
step() {  # <run root> <script>
  mkdir -p $X/$1/watchdog
  echo "$(date -u +%Y-%m-%dT%H:%MZ) $1 queue starts on $(hostname)" >> $X/$1/watchdog/chain.log
  $PY $2 queue >> $X/$1/watchdog/chain.log 2>&1 &
  local q=$!; echo $q > $X/$1/watchdog/chain.pid
  E1_WATCH_ROOT=$X/$1 $PY scripts/id_distill/e1_watchdog.py >> $X/$1/watchdog/watchdog.out 2>&1 &
  wait $q
}
step lmore scripts/positions/lmore.py
$PY scripts/positions/lmore.py publish >> $X/lmore/watchdog/publish.log 2>&1
step lfull scripts/id_distill/lfull.py
export CUDA_VISIBLE_DEVICES=0
$PY scripts/positions/tg.py run >> $X/tg/run_g2.log 2>&1 && $PY scripts/positions/tg.py report >> $X/tg/run_g2.log 2>&1
echo "$(date -u +%Y-%m-%dT%H:%MZ) ALL DONE" >> $X/lmore/watchdog/publish.log
