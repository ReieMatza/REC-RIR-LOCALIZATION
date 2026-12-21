# Does a new embedding stage distil better? (E1 arm D with the headroom composites)

For the worker. Written 2026-12-21 by the planner, agreed with the author. It follows the embedding headroom test
(`reports/embedding/headroom.md`, reading MODEST).

## Why

The headroom test trained new embedding stages and heads on the locked model's frozen pooled features `x_CTF`.
Each trained head, put on top of the locked backbone, is a complete model. We call this a **composite**. The
transformer design 4c beat today's design on synthetic data by 1.4°, but every head collapses on measured
dEchorate zero-shot. The author asks whether a better embedding stage helps once the backbone is adapted to measured
data by distillation, which is our best method so far (E1 arm D: 37.1°, within-microphone r +0.45, 9/12 units).

Two composites are distilled with exactly the E1 recipe:
- **C-4c:** the locked backbone + head `4c`, seed 2024 (`/storage/reie/experiments/embedding/H1/4c_s2024/best.pt`).
  Synthetic test 14.904°, HT twin 21.7°, measured 67.4°.
- **C-3:** the locked backbone + head `3`, seed 2024 (`/storage/reie/experiments/embedding/H1/3_s2024/best.pt`):
  today's design, retrained the same way. Synthetic test 16.567°, twin 26.1°, measured 79.6°.

Comparing C-4c with C-3, not with the existing arm D, isolates the design. Retraining the heads alone already moved
the synthetic error by 3°.

## Fixed rules

1. Never modify the locked model, the headroom checkpoints or any data tree in place.
2. Everything not stated here is **exactly as E1 arm D** (`reports/id-distill/EXPERIMENTS_ID_DISTILL.md` stage 4,
   amendments B and C): the six folds of `reports/id-distill/e1_folds.json`, the filtered HT pairs of stage 3, clamped
   metadata, 5 000 steps, AdamW lr 1e-4 cosine to 1e-6, effective batch 4, 50 % synthetic replay from the locked
   corpus, checkpoints at 2 500 (monitoring) and 5 000 (judged), and the evaluation (held-out measured ID RIRs of the
   fold, 20 clips per RIR, SNR 20 dB, seed 42).
3. Readings are fixed below and applied as written.
4. Code under `scripts/embedding/`; reports under `reports/embedding/`; W&B group `embedding-distill`, runs
   `ed-<C4c|C3>-f<k>-s<seed>`.

## Stage G0: build and check the composites

- **The composite.** Run the locked RecRIR forward up to `x_CTF` (output of `weight_layer` pooling, as cached in H0),
  then the headroom `Net` (`scripts/embedding/heads.py`) on `x_CTF.squeeze(2)` and the same 7 metadata entries. The
  locked `decoder_CTF` stays attached for the reconstruction losses of the synthetic replay, as in E1.
- **Taps.**
  - L_trunk: unchanged, on the output of `ctf_layers[-1]`, with the existing σ.
  - L_emb: on the input of the composite's `angle_fc1` (z after `film_conditioner`), as in E1.
  - L_KL: on the composite's angle logits (τ = 2), as in E1.
- **σ for L_emb.** Recompute σ of z for each composite with the same script, clips and settings that produced the
  existing σ file for the locked model. Write it next to the run outputs and its summary into `G0.md`.
- **Trainable parts, mapped from E1 arm D:**
  - **Trained:** the backbone, and the composite's embedding stage (`Net.emb`) in the role of `embedding_1dconv`.
  - **Frozen, as in E1 arm D:** the heads (`angle_fc1–3`, `radius_head`, `film_angle_1/2`, `film_radius`) and every
    FiLM generator that is frozen in E1 arm D. The embedding stage's own FiLM generators (`films` in 4c, the two
    FiLMs inside `Current` for 3) and `film_conditioner` follow the E1 rule for FiLM generators.
  - List the trainable and frozen parameter names and counts in `G0.md`.
- **Modes.** The teacher is always in eval mode. In the student, BatchNorm is in eval mode (as in E1). Dropout in
  the frozen heads behaves as the locked heads' dropout does in E1. The 4c transformer's dropout follows the
  trainable backbone.
- **Check (must pass before G1).** Live forward passes of each composite (no training) must reproduce the headroom
  numbers, within 0.1° and 0.002 m, on:
  - the standard synthetic test (5 000 clips; C-4c 14.904° / 0.2110 m, C-3 16.567° / 0.2235 m);
  - the dEchorate measured cache protocol (685 RIRs × 20 clips; C-4c raw 67.4°, C-3 raw 79.6°).

  If the check fails: BLOCKED with the numbers, then go to the next QUEUE item.
- **Smoke test.** A 50-step run of each composite, fold 1, seed 2024: memory and time per 100 steps.
- Write `reports/embedding/G0.md`, push, STATUS line.

## Stage G1: the runs

- 2 composites × 6 folds × training seeds **2024, 2025, 2026** = **36 runs**.
- Order: seed 2024, folds 1–6; then seed 2025; then 2026. Run C-4c and C-3 of the same fold and seed in parallel,
  one per GPU.
- **Synthetic guard per composite:** its own standard-protocol test error + 2° (C-4c 16.90°, C-3 18.57°).
- Update `reports/embedding/G1_interim.md` after every pair of runs. One STATUS line per pair with, per unit: correct,
  r, raw (C-4c and C-3 side by side, with E1 arm D of the same fold and seed), memorisation raw and guard.

## Measures (as E1)

For every run at step 5 000, per unit (fold × array):
- within-microphone r and units correct;
- reversals (r ≤ −0.5);
- raw, folded and distance error, edge fraction;
- the fair median (training-source constant per microphone);
- memorisation (raw on the training pairs);
- the synthetic guard;
- the held-out cleaning gap (L_trunk / L_emb / L_KL against that composite's teacher on the HT twin).

Also, for each composite, its teacher ceiling on the HT twins and its zero-shot on the measured RIRs of each fold's
test set.

## Readings (fixed in advance)

**G-A. C-4c distils better than C-3** if all of:
- mean within-microphone r (12 units) of C-4c minus C-3, averaged over the three seeds, is **≥ +0.10**, and it is
  positive in **at least 2 of 3** seeds;
- units correct of C-4c, summed over the seeds (out of 36), is **not lower** than C-3's;
- reversals of C-4c, summed over the seeds (out of 36), are **not higher** than C-3's.

Otherwise: **not shown**.

**G-B. Guard:** every run within its composite's guard. Report any run outside it, and that run's numbers as
invalid.

**Descriptive, no verdict:**
- raw, folded and distance error of C-4c, C-3 and E1 arm D (seeds 2024–2026);
- the fair and oracle medians;
- the teacher ceilings;
- the cleaning gaps.

The raw error is not the verdict because a constant can beat it.

## Report

`reports/embedding/distill.md`, with at the top:
- G-A and G-B;
- per seed: mean r, units correct, reversals and raw for C-4c, C-3 and E1 arm D;
- the pooled table as in `e1.md`.

Then a STATUS summary.
