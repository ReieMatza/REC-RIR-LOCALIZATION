# Cross-validated comparison: distillation vs labels vs both

For the worker. Written 2026-12-09 by the planner, agreed with the author. **Start as soon as the D-big / L-big
report is written; do not wait for an answer from the author or the planner.** Everything not stated here is as
in `reports/distill/EXPERIMENTS_DISTILL.md` (pilot) and its `ANSWERS.md`.

## Why

The pilot (D better than L on new source positions) and D-big / L-big (L-big better on the unseen array, but
perfectly reversed on A1, within-microphone r −0.86) point in opposite directions. Both rest on **two held-out
loudspeakers at fixed positions**: within an array the five microphones are about 5 cm apart and the eleven room
configurations share the geometry, so each ordering test is essentially **one comparison per array**. This
experiment rotates the held-out pair over several folds so that the comparison rests on many distinct source
pairs.

## 1. Data and folds

- Near-wall arrays only: the A0/A1 pair files (`twin-adapt-pairs/dechorate-arr01/twin`), aligned pairs only.
- Sources: S0, S1, S2, S3, S6, S7. **S8 is excluded everywhere.**
- **Folds (fixed before any training):** list all 15 pairs of these six sources; keep the pairs whose true angles
  differ by at least 10° on both arrays (median over the pair's RIRs); from those, choose **6 pairs such that
  every source is held out exactly twice** (if impossible, as evenly as possible), taking the first valid choice
  in lexicographic order. Write the folds to `reports/distill-cv/folds.json` and report them before launching.
- In each fold: the two held-out sources never appear in training; training uses the other sources (S8
  excluded) on **both** A0 and A1.
- **Teacher-error filter** on training pairs, as in D-big: drop pairs whose per-RIR median prediction of the locked
  model on the twin is more than 20° from the true angle. Same filtered pairs for every arm of a fold. Report the
  counts per fold and source.

## 2. Arms (per fold)

| arm | loss on the real pairs |
|---|---|
| **D** | L_KL + L_emb + L_trunk against the teacher on the twin (as the pilot) |
| **L** | the original localization losses with the true labels |
| **DL** | D's three terms **plus** L's localization losses with the true labels (all weights 1) |

Synthetic replay (50 % of every batch), frozen heads and FiLM generators (FiLM applied), BatchNorm in eval mode,
σ from the pilot (`experiments/distill/sigma.pt`): as the pilot.

## 3. Training

**5 000 optimizer steps**, AdamW lr 1e-4 with cosine to 1e-6 over 5 000 steps, effective batch 4, seed 2024,
clipping as the locked config. Checkpoints at 2 500 (monitoring only) and 5 000 (**judged**). One run per GPU.

**Order** (so the core answer arrives first): D and L for folds 1–6 (12 runs), then DL for folds 1–6 (6 runs).
About 3.5 h per run on one GPU, two GPUs in parallel: about 21 h for D and L, then about 10 h for DL.

## 4. Evaluation (each run, at 2 500 and 5 000)

dEchorate protocol (20 clips per RIR, SNR 20 dB, seed 42, validation speech quick, train noise), on all measured
A0/A1 RIRs of the fold's two held-out sources. Per array (A0 and A1 separately) and pooled:
- raw angle MAE (clip level and per-RIR median), edge fraction, distance MAE;
- **pairwise order accuracy** and **within-microphone r** (per-RIR medians), as in D-big;
- metadata swapped between arrays (A0_Mk ↔ A1_M(k+5));
- references on the same RIRs: training-source constant per position (median of the fold's training labels at
  that microphone), the locked model (step 0, evaluated once per fold), the teacher on the twin (ceiling);
- memorisation: raw MAE on the fold's training sources;
- synthetic guard on the 1000-RIR subset.

## 5. Pooled analysis (the decision)

**Unit = one fold × one array: 12 units.** For each unit and arm, at step 5 000: whether the majority of microphone
positions order the two held-out sources correctly ("unit correct"), the unit's within-microphone r, and its raw
error against the training-source constant.

Fixed in advance:
- **An arm generalizes** if it is unit-correct in at least 9 of 12 units **and** its mean within-microphone r over
  the 12 units is at least 0.4.
- **Arm X is better than arm Y** if X's within-microphone r is higher in at least 9 of 12 units **and** the mean
  difference is at least 0.2. Compare D vs L, DL vs L and DL vs D.
- Also report everything on the **teacher-reliable units** only (units where the teacher on the twin is
  unit-correct), labelled secondary. The teacher's own mistakes cap what D can reach, but not L.
- Report a sign test p-value for each comparison (labelled descriptive; the 12 units share rooms and
  microphones).

## 6. Weights & Biases (the author monitors the runs there)

Log every run to W&B as the D-big runs are:
- project `rec-rir-localization`, group **`distill-cv`**, run name `cv-f<k>-<arm>` (e.g. `cv-f3-DL`);
- the config: fold number, held-out sources, training sources, filtered pair counts, arm, every hyper-parameter;
- the training metrics (every loss term per group) and each checkpoint's evaluation (per array and pooled);
- after each completed fold, a W&B table with the per-unit results so far, and at the end the pooled table of
  section 5.

Use the API key already stored on the host. Never print it, commit it or write it into a report. If W&B is
unreachable, keep training, log locally, back-fill later with `scripts/distill/wandb_sync.py`, and note it in
`STATUS.md`.

## 7. Reporting and autonomy

- One `STATUS.md` line per finished run (fold, arm, per-array order accuracy and within-mic r, raw, synthetic
  guard). Push after each.
- `reports/distill-cv/interim.md`: the unit table so far, updated after every finished fold. Push.
- Final: `reports/distill-cv/report.md` with the verdicts of section 5 at the top, fold list, per-fold tables,
  pooled tables, exact commands and commit hash.
- **Do not wait for the author or the planner at any point.** If something blocks a run, record it in
  `STATUS.md`, skip to the next run, and return to it at the end.
- After the report: continue with the queue in the handoff (task 4, the source-holdout folds of R6). No other
  training without the author's go-ahead.
