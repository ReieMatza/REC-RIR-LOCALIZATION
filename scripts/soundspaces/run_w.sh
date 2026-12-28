#!/usr/bin/env bash
# W1/W2 evaluations, one at a time (about 27 min each); W1 waits for its rendering.
cd /storage/reie/REC-RIR-LOCALIZATION || exit 1
export CUDA_VISIBLE_DEVICES=0
P=/storage/reie/.venv_custom_ssh/bin/python; L=/storage/reie/data/soundspaces/w1.log
$P scripts/soundspaces/w.py run w2_rebuild w2_v1 w2_v2 || exit 1
until grep -aq "ALL DONE" $L; do pgrep -f soundspaces/w1.py > /dev/null || { sleep 5; grep -aq "ALL DONE" $L || { echo "W1 rendering died"; break; }; }; sleep 5; done
$P scripts/soundspaces/w.py run w1_s00 w2_v3 w2_v4 w1_s03 && echo "ALL DONE"
