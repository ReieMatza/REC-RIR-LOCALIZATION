# Handoff for the new worker (2× RTX A5000)

Written 2026-12-11 by the planner: the Claude session that writes the experiment plans and reads the results.
It is for the agent that runs experiments on the cluster from now on. The previous worker was shut down after
finishing the data-limit plan. Read this file first.

## 1. The project in short

**The paper.** An IEEE journal paper by Reie Matza (the author) and Bracha Laufer-Goldshtein, "Room-Conditioned
Monaural Speaker Localization Across Acoustic Environments". The method (GeoMAL) uses a pretrained Rec-RIR
backbone that estimates the room response (CTF) from one microphone's speech. Angle and distance heads read the
position from it. Room metadata (7 entries) conditions the network through FiLM. The microphone sits near a wall
(y = 0).

**Locked model** (the teacher, and the starting point of every adaptation run; never modify it):
- checkpoint `/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar` (epoch 40);
- config `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`.

**The real-data problem.** On measured dEchorate (arrays A0/A1, near-wall) the locked model collapses:
predictions land at 0° or 180°. On the simulated twin of the same responses it works. Many simulator-side causes
were ruled out.

**Adaptation results so far** (all on branch `twin-adapt`, `reports/`):
- **Distillation.** The student hears the measured response; the target is the teacher's representation on
  the twin. It removes the collapse.
- **The six-fold cross-validation** (`reports/distill-cv/report.md`) compared distillation (D), labels (L) and
  both (DL). None of them generalizes to new source positions by the fixed rule (8–9 of 12 units, within-mic
  r about 0.35), and none beats another.
- **The data-limit plan** (`reports/data-limit/report.md`): the error falls steadily with the number of training
  source positions (70° → 55° → 45° → 33° → 31° for k = 0 … 4). The ordering measures are noisy. Coverage and
  loudspeaker type were inconclusive.

**What is still missing** (your tasks below):
- a constant baseline at every point of the learning curve;
- the learning curve on all six folds;
- two round-2 reports.

## 2. Where things are

- **Code:** `ReieMatza/REC-RIR-LOCALIZATION`, branch **`twin-adapt`** (latest commit `f7a9721`). On the cluster the
  checkout is `/storage/reie/REC-RIR-LOCALIZATION`. The distillation code is in `scripts/distill/`:
  - `train_distill.py`;
  - `cv_*.py` for the cross-validation;
  - `dl_*.py` for the data-limit runs (`dl_run.py`, `dl_ab.py`, `dl_report.py`);
  - `wandb_sync.py`.
- **Reports and status:** `reports/` on the branch, and `reports/twin-adapt/STATUS.md`, where the newest line is at
  the top. Keep using both.
- **Plans you need:**
  - `reports/data-limit/EXPERIMENTS_DATA_LIMIT.md`: the learning-curve definitions;
  - `reports/distill-cv/EXPERIMENTS_DISTILL_CV.md`: folds, filter, losses, evaluation;
  - `reports/round2/EXPERIMENTS_ROUND2.md`: R1 and R6, with the corrections at the end.
- **Outputs:** `/storage/reie/experiments/`, in `distill/`, `distill-big/`, `distill-cv/`, `data-limit/` and
  `twin-adapt/phase3-source-holdout-g0` / `-g1`.
- **Data:** `/storage/reie/data/`, with pair files in `twin-adapt-pairs/dechorate-arr01/twin`. The fold
  definitions are `reports/distill-cv/folds.json`; the learning-curve subsets are `reports/data-limit/subsets.json`.
- **Python:** `/storage/reie/.venv_custom_ssh/bin/python`, run from the repo root. Push with
  `/storage/reie/.tools/gh`, as before.
- **W&B:** project `rec-rir-localization`. Check that this host is logged in. If it is not, tell the author in
  `STATUS.md`, log locally, and back-fill later with `scripts/distill/wandb_sync.py`. Never print or commit a key.

## 3. Hardware: check this first

You have **two RTX A5000 (24 GB)**, against 48 GB before.
1. **Storage.** Check that `/storage/reie` is mounted and that the checkout, data and checkpoints above are
   readable.
2. **Memory.** Run a 50-step smoke test of a distillation run (arm D, any fold) at per-GPU batch 2 with 2-step
   accumulation. If it does not fit, use per-GPU batch 1 with 4-step accumulation. The effective batch must stay
   4. Record the setting and the time per 100 steps in `STATUS.md`.
3. **Evaluation workers.** Keep the evaluation loader workers low if `/dev/shm` is small, as the previous scripts
   do.

## 4. Rules (unchanged)

1. Never modify the locked checkpoint or any data tree in place.
2. No invented or carried-over numbers. Every number states checkpoint, split, clips or RIRs, SNR and seed.
3. Readings and verdicts fixed in a plan are applied as written, never changed after seeing results.
4. No training beyond this queue without the author's go-ahead (in particular not R8.2 or R9).
5. Report as you go: a `STATUS.md` line per finished step, reports pushed to `twin-adapt`, small files only.
6. Do not wait for the author or the planner. If something blocks, record it, skip ahead, and come back to it at
   the end.
7. Do not change the paper.

## 5. The queue

### Task 0. Take stock (no GPU)

Check that no old job is still running on any GPU or holding locks. List anything from the previous worker that
is half-done. Push `reports/handoff-stock-3.md`.

### Task 1. Learning curve: constant baseline at every point (no GPU, do first)

A model that only learns the range of angles in the room also improves as positions are added. So every point of
the learning curve needs the matching constant.

For every unit of the learning curve (k = 0 … 4; for k = 0 use the k = 4 sources):
- compute the **training-source constant** of that run's training subset. Per room configuration and microphone,
  it is the median of the true angles of the subset's sources at that position, before the teacher filter.
- apply it to the fold's held-out pair, and report its raw error (per-RIR median) next to D's.

Add to `reports/data-limit/report.md`, section C: the columns `const_raw` and `D_raw − const_raw` per unit; their
means per k; and a plot of D's raw error and the constant's raw error against k.

**Reading, fixed in advance:** "the error drop goes beyond learning the angle range" if, averaged over units, D's
raw error is at least 10° below the constant at every k ≥ 2. Push, with a `STATUS.md` line.

### Task 2. R6 report (no GPU)

Folds 2–6 of the one-source-held-out heads-only fine-tuning finished on 2026-12-11 (outputs in
`/storage/reie/experiments/twin-adapt/phase3-source-holdout-g0` and `-g1`; folds 0 and 1 earlier). Write
`reports/round2/R6.md` as specified in `EXPERIMENTS_ROUND2.md`, R6, including the corrections at its end:
- the training-source constant as the reference;
- the oracle constant labelled as such;
- metadata swapped between arrays.

Note the difference from the existing `R6_10fold.md`.

### Task 3. R1: the missing column (GPU, evaluation only, short)

R1 left the "metadata swapped between arrays" column of the A6 tables pending a free GPU. Run it and update
`reports/round2/R1.md`.

### Task 4. Learning curve on all six folds, consistent schedule (GPU, about 1.5 days)

The curve so far uses three folds (f1, f2, f5). Its k = 4 points also come from 5 000-step cross-validation runs
evaluated at step 2 500, not from full 2 500-step runs. Fix both:
- **k = 4:** a fresh 2 500-step D run (cosine over 2 500 steps) for **all six folds**, with all four training
  sources. Name them `lc-f<k>-n4`. That is 6 runs.
- **f3, f4, f6:** k = 1, 2, 3 with two subsets each, drawn exactly as in `subsets.json` (seed 2026, before any
  training). Write them to `reports/data-limit/subsets_f346.json` and report them before launching. That is 18
  runs.
- Everything else as the data-limit plan (arm D, 2 500 steps, teacher filter, evaluation per array, coverage
  share, synthetic guard, W&B group `data-limit`). One run per GPU.

**Pooled curve over all six folds** (12 units per k and subset): mean within-microphone r, share of units correct
and raw error, each with spread, and the constant from task 1 at every point. Apply the data-limit plan's reading
(section C) and the task-1 reading to the six-fold curve.

Write `reports/data-limit/report_6fold.md`. Update `reports/data-limit/interim.md` after each finished fold.

### After the queue

Write a short summary at the top of `STATUS.md` and stop. Further training needs the author's go-ahead.
