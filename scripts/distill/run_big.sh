#!/usr/bin/env bash
# D-big / L-big launcher (reports/distill-big/EXPERIMENTS_DISTILL_BIG.md): D-big on GPU 0, L-big on GPU 1, 7500 steps,
# one big_eval watcher per arm on the arm's GPU. Usage (repo root): bash scripts/distill/run_big.sh
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
B=/storage/reie/experiments/distill-big
cd $REPO
mkdir -p $B/D $B/L
COMMON="--pairs $B/pairs_train.csv --balance group --steps 7500 --ckpt-every 2500 --device cuda:0"
CUDA_VISIBLE_DEVICES=0 $PY scripts/distill/train_distill.py --arm D $COMMON --kl-groups G1 --sigma $B/sigma.pt --out $B/D >> $B/D/train.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/distill/train_distill.py --arm L $COMMON --out $B/L >> $B/L/train.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 $PY scripts/distill/big_eval.py watch --arm D --run $B/D --device cuda:0 >> $B/D/watch.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/distill/big_eval.py watch --arm L --run $B/L --device cuda:0 >> $B/L/watch.log 2>&1 &
wait
