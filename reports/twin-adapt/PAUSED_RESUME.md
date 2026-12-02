# Paused 2026-12-02 ~18:40 UTC (GPUs freed for another task)

## Twin-adapt phase 3 (source-holdout heads-only few-shot)
Done: fold 0 (S0, phase3-source-holdout-g0/fold_00_S0), fold 1 (S1, phase3-source-holdout-g1/fold_01_S1).
Interrupted (no summary, will rerun from scratch): fold 2 (S2, was at its last epoch), fold 3 (S3, epoch 1).
Remaining: folds 2, 4, 6 (g0) and 3, 5 (g1). `--resume` skips finished folds. Resume (from the repo root):
    rm -rf /storage/reie/experiments/twin-adapt/phase3-source-holdout-g0/fold_02_S2 /storage/reie/experiments/twin-adapt/phase3-source-holdout-g1/fold_03_S3
    setsid nohup bash scripts/twin_adapt/run_phase3.sh > /storage/reie/experiments/twin-adapt/phase3.log 2>&1 < /dev/null &

## Non-specular early energy test
Done (per_entry_preds.csv): C1_W5, C2_W5, C2-noise_W5, R-meas_W5 (phase 0 reuse), C1_W10, C2_W10, C2-noise_W10,
measured/twin references; part 2: all 7 conditions (part2/preds_*.csv).
Remaining: C4_W5, R-meas_W10, C4_W10, then report + spotcheck. Trees are built; part1-eval skips finished conditions.
    CUDA_VISIBLE_DEVICES=0 python scripts/nonspecular/nonspecular.py part1-eval --conds C4_W5 R-meas_W10 &
    CUDA_VISIBLE_DEVICES=1 python scripts/nonspecular/nonspecular.py part1-eval --conds C4_W10; wait
    python scripts/nonspecular/nonspecular.py report && python scripts/nonspecular/nonspecular.py spotcheck
(partially written eval dirs of the interrupted conditions have no per_entry_preds.csv and are redone)

Scheduled check-ins for these were cancelled.
