#!/usr/bin/env bash
# SS2 evaluations, one at a time (the GPU is the limit, about 27 min per row); main rows first, then the descriptive extras.
cd /storage/reie/REC-RIR-LOCALIZATION || exit 1
export CUDA_VISIBLE_DEVICES=0
/storage/reie/.venv_custom_ssh/bin/python scripts/soundspaces/ss2.py run twin meas s00 s03 s06 s01 s03_nocal s00_nocal s06_nocal s01_nocal && echo "ALL DONE"
