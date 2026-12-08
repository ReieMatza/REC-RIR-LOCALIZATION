# Handoff stock-taking

Written 2026-12-08 by the new worker (HANDOFF_NEW_WORKER.md, section 5). Status of every round-2 item and queued
task, from what exists on disk (`/storage/reie/experiments/`) and on the repo branches. "Report" means a report the
planner or author can read in the repo; none of the round-2 reports below exist in the repo except R2 and R10.

| item | status | what exists |
|---|---|---|
| R1 dEchorate fine-tuning controls | **partial: computed, report missing** | `/storage/reie/experiments/r1-dechorate-controls/` (`compute_controls.py`, `regen_preds_zero.py`, `r1_per_fold.csv`, `r1_pooled.csv`, logs). `compute_final.log`: "folds 17 missing_zero 0", so the missing `preds_zero_*.csv` (R1.4) were already regenerated. The log says a report was written to a Cursor agent store (`…/docs/round2-r1-dechorate-controls.md`), which is not on this pod or in the repo. The pooled CSV has a training-source constant column (`train_const_*`) and oracle columns. To do: check the constant is fitted on training-source labels (handoff correction), write `reports/round2/R1.md`, and state how "35.4°" was computed. |
| R2 | done (reported to the author) | — |
| R3 timing and level cues | **not started** | nothing found (no `r3*` folder or branch). |
| R4 unified synthetic protocol | **partial: evaluations done, report missing** | `/storage/reie/experiments/r4-unified-protocol/` with `R4_EVALS_COMPLETE`: A3 (`a3/a3_summary.json`), A4 (`a4/a4_summary_r4_c2*.json`, both GPU halves), A5 SNR breakdowns for seed 2024 and seed 2025 (`a5/`, `a5-seed2025/`), A8 (`a8/a1_summary.json`). To do: write `reports/round2/R4.md` with the round-1 value next to every new one. |
| R5 Neri implementation check | **partial: five folds run, report missing** | `/storage/reie/experiments/a7-neri-baselines/r5_synthetic_both/` (authors' code at commit in `COMMIT.txt`, one local edit: `verbose=` removed from `ReduceLROnPlateau` for the newer torch). `results/sweep_summary.csv`: test MAE per fold 1.228, 1.183, 1.388, 1.332, 1.342 m (n = 500 each). Their reference: 1.29 m (1.17–1.41). To do: write `reports/round2/R5.md` with the pass/fail decision. |
| R6 = twin-adapt phase 3 | **partial** | folds 0 (S0) and 1 (S1) done (`twin-adapt/phase3-source-holdout-g0/fold_00_S0`, `-g1/fold_01_S1`); folds 2 and 3 interrupted (to be deleted and rerun, per PAUSED_RESUME.md); 4–6 not started. Branch `cursor/r6-source-holdout-369d` has DataLoader fixes for the small `/dev/shm`. Task 4 of the queue. |
| R7 lineage of the locked model | **not started** | nothing found. |
| R8.1 Neri checkpoints on the standard protocol | **done, report missing** | `/storage/reie/experiments/a7-neri-baselines/r8_c2_eval/eval_c2_{dist_only,dist_angle,dist_angle_meta}.json` (n = 5000, SNR U[5, 20], C2 lists). |
| R8.2 Neri variants retrained on 100k | **partial, started before R5 was reported** | `/storage/reie/experiments/a7-neri-baselines/r8_100k/`: `dist_only` and `dist_angle` finished (`result_*.json`); `dist_angle_meta` launched 2026-11-22 (`meta_launched.flag`), no result file. The plan puts R8.2 after a passing R5, so its status depends on R5. |
| R9 | not started (author's go-ahead needed) | — |
| R10 | done (reported to the author) | `/storage/reie/experiments/r10-wall-pattern-twin-s2033/` |
| Non-specular test | **skipped by the author's decision (2026-12-08)** | conditions computed so far stay in `/storage/reie/experiments/nonspecular/`; no report. |
| Task 1 distillation pilot | **running** | see `reports/distill/` and STATUS.md. |

Next, while the GPUs train the distillation arms: the no-GPU reports R7, R3, R1 (task 2), then R4, R8 and R5 reports
from the existing outputs (no rerun unless a check fails), then phase 3 (task 4).
