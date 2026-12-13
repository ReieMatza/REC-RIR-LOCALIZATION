# Work queue

Maintained by the planner (and the author). The worker does the items in order and marks each one done here, with
the commit. Last updated by the planner: 2026-12-13.

**Hardware note (2026-12-13):** one RTX A6000 (48 GB). Run one job at a time. Keep **per-GPU batch 2 with 2-step
accumulation** (effective batch 4), exactly as the other learning-curve runs, so the six-fold curve stays
comparable; do the CLAUDE.md smoke test once and record the time per 100 steps.

## 1. Six-fold learning curve: finish (task 4 of `reports/HANDOFF_WORKER3.md`)

**DONE 2026-12-13T09:15Z (worker 4):** all 24 runs evaluated; `reports/data-limit/report_6fold.md` written (commit 1fd562e).

State on 2026-12-13 (after the worker of 2026-12-12 evening went offline):
- **Done:** all six k = 4 runs; f3, f4 and f6 at k = 1 and k = 2; **f3 at k = 3 (both subsets, evaluated
  2026-12-12 20:10Z)**. That is 20 of 24.
- **Remaining:** the **four k = 3 runs of f4 and f6** (subsets in `reports/data-limit/subsets_f346.json`), one after
  the other. Check `/storage/reie/experiments/data-limit/lc/` and `spk/` for half-done runs first (no step-2500
  evaluation = half-done: move to `_interrupted/` and rerun).

Then write `reports/data-limit/report_6fold.md` exactly as task 4 asks:
- the pooled six-fold curve, with spread;
- the training-source constant at every point;
- the data-limit reading (section C of `EXPERIMENTS_DATA_LIMIT.md`) and the task-1 reading (D at least 10° below
  the constant at every k ≥ 2), both applied as written.

## 2. R6: one-source-held-out heads-only folds 2–6, and the report

**DONE 2026-12-13T19:45Z (worker 4):** folds 2–6 trained on one GPU (`scripts/twin_adapt/run_phase3_r6_1gpu.sh`), `reports/round2/R6.md` written (commit 8516f0b).

Folds 0 and 1 are done. Folds 2–6 never finished (see the 2026-12-11 20:09Z correction in STATUS). Run them with
`scripts/twin_adapt/run_phase3.sh`, adapted to one GPU, all remaining folds in sequence (say what you changed), then write
`reports/round2/R6.md` as task 2 of the handoff specifies.

## 3. Stop

**DONE 2026-12-13T19:45Z (worker 4):** summary at the top of STATUS; worker stopped.

Write the summary at the top of STATUS and stop. Nothing else without a new item here.
