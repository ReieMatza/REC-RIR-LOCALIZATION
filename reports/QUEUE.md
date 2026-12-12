# Work queue

Maintained by the planner (and the author). The worker does the items in order and marks each one done here, with
the commit. Last updated by the planner: 2026-12-12.

## 1. Six-fold learning curve: finish (task 4 of `reports/HANDOFF_WORKER3.md`)

State on 2026-12-12 14:54Z:
- **Done:** all six k = 4 runs (`lc-f<k>-n4`); f3, f4 and f6 at k = 1 and k = 2 (12 runs).
- **Remaining:** the **six k = 3 runs** of f3, f4 and f6 (subsets in `reports/data-limit/subsets_f346.json`).
  Check for half-done run folders first (`/storage/reie/experiments/data-limit/lc/` and `spk/`).

Then write `reports/data-limit/report_6fold.md` exactly as task 4 asks:
- the pooled six-fold curve, with spread;
- the training-source constant at every point;
- the data-limit reading (section C of `EXPERIMENTS_DATA_LIMIT.md`) and the task-1 reading (D at least 10° below
  the constant at every k ≥ 2), both applied as written.

## 2. R6: one-source-held-out heads-only folds 2–6, and the report

Folds 0 and 1 are done. Folds 2–6 never finished (see the 2026-12-11 20:09Z correction in STATUS). Run them with
`scripts/twin_adapt/run_phase3.sh` (adapt it to the available GPUs and say what you changed), then write
`reports/round2/R6.md` as task 2 of the handoff specifies.

## 3. Stop

Write the summary at the top of STATUS and stop. Nothing else without a new item here.
