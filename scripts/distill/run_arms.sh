#!/usr/bin/env bash
# Distillation pilot launcher (EXPERIMENTS_DISTILL.md, ANSWERS.md 8): D on GPU 0 then D-film on GPU 0; L on GPU 1.
# One evaluation watcher per arm on the arm's GPU (evaluates each checkpoint as it appears, writes STATUS, pushes).
# Usage (repo root): bash scripts/distill/run_arms.sh
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
EXP=/storage/reie/experiments/distill
cd $REPO
mkdir -p $EXP/D $EXP/L $EXP/Dfilm
train() {  # arm gpu
  CUDA_VISIBLE_DEVICES=$2 $PY scripts/distill/train_distill.py --arm $1 --out $EXP/$1 --device cuda:0 >> $EXP/$1/train.log 2>&1
}
watch() {  # arm gpu
  CUDA_VISIBLE_DEVICES=$2 $PY scripts/distill/eval_distill.py watch --arm $1 --run $EXP/$1 --device cuda:0 >> $EXP/$1/watch.log 2>&1
}
( train D 0; train Dfilm 0 ) &
( train L 1 ) &
watch D 0 &
watch L 1 &
watch Dfilm 0 &
wait
