# Distillation on in-distribution data only

For the worker. Written 2026-12-16 by the planner, agreed with the author. Follows the distillation pilot
(`reports/distill/`), D-big (`reports/distill-big/`), the cross-validation (`reports/distill-cv/`) and the learning
curve (`reports/data-limit/report_6fold.md`). Everything not stated here is as in
`reports/distill/EXPERIMENTS_DISTILL.md`, its `ANSWERS.md`, and `reports/distill-cv/EXPERIMENTS_DISTILL_CV.md`.

**This plan runs in stages with stop points (after stages 1, 1b and 3). `QUEUE.md` lists only the stages the author has released. Do
not start a stage that `QUEUE.md` does not list.**

## Amendments 2026-12-16, after stage 1 (agreed with the author)

Stage 1 (`stage1.md`, commit 991ed6c) showed three things:
- the in-distribution set is the same 685 A0/A1 pairs used before, plus 37 BUT RIRs;
- the teacher's twin failures are concentrated at near-endfire positions (A0 × S8 3.5°, A1 × S8 177.2°, A0 × S1 13.9°);
- the locked model localizes the in-distribution BUT measured RIRs zero-shot reasonably well (31.2° raw, within-microphone r 0.77, 37 RIRs).

Changes:
1. **New stage 1b** (evaluation only) before stage 2: synthetic error by angle, and re-simulated twins with room
   height and RT60 inside the corpus range. Then stop point 1b.
2. **Gate (c) of stage 2 is a number:** the new teacher on the dEchorate ID twins, for **each of A0 and A1**, raw
   error ≤ 25° and within-microphone r ≥ 0.6. If it fails, E1 and E2 are not run; report and stop.
3. **Fidelity** counts only units where the teacher-on-twin within-microphone r is ≥ 0.5 (see Verdicts).
4. **The 23 pairs of `stage1/tables.md` T6** (twin's strongest peak is a reflection) are dropped from **training**
   and kept in the **test** sets. Testing uses only the measured RIR and the label.
5. **E2 is exploratory:** folds C236 and L212 only (no dEchorate fold), arms D and L, reported without a verdict.

## Why

In earlier runs the student learned from pairs the teacher was not built for:
- dEchorate's room height (2.355 m) is below the corpus range (2.5–6 m);
- 6 of the 11 dEchorate configurations have an RT60 below the corpus minimum (0.14–0.19 s against 0.2 s);
- D-big used arrays 2–5 and all of BUT;
- the teacher-error filter removed 35–40 % of the A0/A1 training pairs.

The author's hypothesis is that these noisy targets hold the student back. This plan:
1. keeps only measured data whose geometry the teacher was trained on;
2. extends the teacher to the room heights and RT60 values of that data;
3. re-tests the distillation framework on that data only.

## Fixed rules

1. Never modify the locked model (`/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar`,
   config `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`) or any data tree in place.
   The extended teacher of stage 2 is a **new** checkpoint.
2. **No manual exclusions.** No source or array is excluded by name (not S8, not arrays 2–5). The rules of
   stage 1 decide what is in distribution.
3. Each run has a fixed length and is judged on its last checkpoint. Intermediate checkpoints are reported only.
4. Verdicts are fixed below and applied as written.
5. No source position and no microphone position is ever in both training and test of a fold. In dEchorate a
   source is held out in all 11 configurations, because they share its position.
6. Arms: **D** (distillation) and **L** (true labels). DL is not run.
7. Code under `scripts/id_distill/`; reports under `reports/id-distill/`; W&B project `rec-rir-localization`,
   group `id-distill`; one STATUS line per finished step.

## Stage 1: the in-distribution filter and data report (CPU and evaluation only)

### 1.1 The corpus envelope

For each quantity in the table of 1.2, compute its **empirical minimum and maximum over the training split of the
locked corpus** (`rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033`). Use whatever per-RIR
geometry the corpus stores (`rir_localization.csv`, the generator's configuration list or the RIR metadata). If a
quantity is not stored, take it from the generator's flags (the `miczfree-s2033` command at the end of
`dataset/gen_rir.py`) and say so in the report.

**Generator flags (what the envelope should roughly be):**
- room 3–15 × 3–15 × 2.5–6 m;
- microphone 0.2–1.1 m from the y = 0 wall (`mic_wall_offset` 0.2, `mic_edge_width` 0.9);
- microphone height 0.8–2.0 m; source height 0.5–2.2 m;
- source elevation ≤ 35°; source–array distance ≥ 0.3 m;
- sources in the inward half-space;
- source distance to the walls ≥ `min_dist_to_wall` (function default 1 m; confirm the value actually used);
- RT60 0.2–1.5 s.

### 1.2 Rules, per measured RIR

Candidates:
- **dEchorate:** **all 6 arrays**, all directional and omnidirectional sources, all 11 configurations. Use the
  existing trees and pair files: `dechorate-arr01`, `dechorate-arrX`, `twin-adapt-pairs/...`.
- **BUT:** all 9 rooms (`twin-adapt-pairs/but-all`).

Work in the rotated frame of the existing trees. Recompute the nearest plan wall from the room size and the
microphone position. If a tree did not rotate the nearest wall to y = 0, rotate it there with the same four
proper rotations as `scripts/twin_adapt/build_but_all.py`, and say which RIRs this affected.

A RIR is **in distribution (ID)** if all of these hold:

| # | Rule |
|---|---|
| R1 | Room is rectangular (not L-shaped), width and depth inside the corpus envelope |
| R2 | The microphone's nearest plan wall is y = 0 (strictly nearer than the other three walls) |
| R3 | Microphone distance to y = 0 inside the envelope (expected 0.2–1.1 m) |
| R4 | Microphone distance to the side walls x = 0 and x = Lx at least the envelope minimum (expected 0.2 m) |
| R5 | Microphone height inside the envelope |
| R6 | Source in front of the microphone (source y > microphone y), so its angle label is in [0°, 180°] |
| R7 | Source distance to every plan wall at least the envelope minimum |
| R8 | Source height inside the envelope |
| R9 | Source elevation relative to the microphone inside the envelope (expected ≤ 35°) |
| R10 | Source–microphone distance inside the envelope (expected ≥ 0.3 m) |
| R11 | Room height inside the **extended** range of stage 2 (2.3–6 m) |
| R12 | RT60 (the value in the pair metadata) inside the **extended** range of stage 2 (0.12–1.5 s) |
| R13 | The measured and twin RIRs pass the 2 ms alignment rule; for BUT also the geometry-consistency rule of `reports/twin-adapt/phase1.md` |

Save one row per candidate RIR: dataset, room, configuration, array, microphone, source, every quantity, a
pass/fail flag per rule and the final ID flag. Commit the file if it is under 1 MB; otherwise keep it under
`/storage/reie/experiments/id-distill/` and commit a summary.

### 1.3 Twin check

Confirm that the twins were simulated exactly like the corpus RIRs: the same `generate_rir_gpu` path and the same
absorption-weight sampling (corpus `wall_abs_weights_lims` against the twin's `ABS_WEIGHT_LIMS`). Also check the
same `att_diff` and `Tmax` handling, the same sampling rate and the same normalisation. List every difference.
Do not regenerate anything in this stage.

### 1.4 Zero-shot evaluation on the ID set (locked model, evaluation only)

On all ID RIRs, dEchorate protocol (20 clips per RIR, SNR 20 dB, seed 42, `config/reie_validation_speech_quick.txt`,
`config/reie_train_noise.txt`), locked model:
- on the **twins** and on the **measured** RIRs;
- raw, folded and distance error, edge fraction, r(angle);
- pooled, per dataset, per array or room, and per source.

Report the same for the candidates that failed only R11 or R12, separately.

### 1.5 Report (`reports/id-distill/stage1.md`), then stop

1. The envelope table, with its source (corpus metadata or generator flag) for each quantity.
2. Counts per dataset × array or room × source × configuration: candidates, ID, and the number removed by each
   rule (first failing rule, and all failing rules).
3. Per room: the number of distinct ID microphone positions and distinct ID source positions, and **per
   microphone position, how many ID sources it has**. The ordering test needs at least two.
4. For dEchorate: which source pairs are at least 10° apart (median over shared positions) at how many shared ID
   microphone positions.
5. Histograms of every quantity against the envelope (small PNGs).
6. The twin check (1.3) and the zero-shot table (1.4).

Then write a STATUS line and **stop** (stop point 1). Stage 2 starts only when `QUEUE.md` lists it.

## Stage 1b: where the teacher's twin failures come from (evaluation only)

No training. Locked model throughout. Code under `scripts/id_distill/`. Report: `reports/id-distill/stage1b.md`.

### 1b.1 Synthetic error by angle

Data: the standard synthetic test protocol (locked corpus test split, n = 5000, SNR U[5, 20] dB, held-out C2
speech and noise lists, the seed of the 19.557° reference). If per-clip predictions of that run already exist, reuse
them and say which run; otherwise rerun it.

Per 10° bin of the true angle (0–10, …, 170–180):
- n;
- raw and folded angle error (mean and median);
- **flip rate**: the share of clips with raw error > 90° and folded error < 30°;
- distance error.

Also:
- per bin of the source's offset from the microphone's wall-parallel line (sy − my: 0–0.1, 0.1–0.25, 0.25–0.5,
  0.5–1, > 1 m);
- per bin of |elevation| (0–10, 10–20, 20–35°);
- the 0–20° and 160–180° bins split by elevation (< 15° against ≥ 15°), because S8 has an elevation of 23–25°.

Tables and one small plot (error and flip rate against angle).

### 1b.2 Re-simulated dEchorate twins

For all 685 dEchorate ID RIRs, re-simulate the twin with the twin generator, the same positions and the **same
absorption-weight draws** as the stored twins (replay, as in the stage 1 twin check). Change only:
- **H:** room height 2.5 m (instead of 2.355 m); RT60 unchanged;
- **T:** RT60 = max(RT60, 0.2 s); room height unchanged;
- **HT:** both.

The room metadata given to the model matches the variant (height and/or RT60). Keep the new twins under
`/storage/reie/experiments/id-distill/stage1b/`; never overwrite the stored twins.

Evaluate the locked model on the original twins and on H, T and HT with the dEchorate protocol (20 clips per RIR,
SNR 20 dB, seed 42, `config/reie_validation_speech_quick.txt`, `config/reie_train_noise.txt`). Report, for each
variant:
- raw, folded and distance error, flip rate, within-microphone r, order accuracy;
- pooled, per array, and per array × source (the table of `stage1.md` section 4);
- per configuration for T and HT.

### 1b.3 Readings (fixed in advance)

- **Range explains the flips:** a variant (H, T or HT) brings the twin raw error to **≤ 25° on each of A0 and
  A1**, and S8 to **≤ 45° raw on both arrays**. Then stage 2 extends that parameter as planned.
- **Endfire weakness:** no variant meets that, **and** the synthetic raw error in the 0–20° and 160–180° bins is
  **≥ 2 × the overall synthetic raw error**. Then the flips are a weakness of the model at endfire, not a range
  problem, and stage 2 as written would not fix them.
- **Neither:** report it as such.

Write `stage1b.md` with the reading at the top, a STATUS line, and **stop** (stop point 1b).

## Stage 2: extend the teacher (released after stop point 1)

The extended ranges are room height 2.3–6 m and RT60 0.12–1.5 s, plus any other quantity that stage 1 shows
outside the envelope for ID candidates (except the wall distances, which define the method). The planner will
fix the final list in `QUEUE.md`.

- **Supplementary corpus.** Same generator command as the locked corpus, new seed 2040, sizes 30 000 / 2 500 /
  2 500. Every RIR lies in the **new region**: one third with room height in [2.3, 2.5) m, one third with RT60
  in [0.12, 0.2) s, one third with both. All other parameters are as in the locked corpus. The generator's own
  RT60 feasibility check decides which rooms can reach a low RT60. Report how many draws it rejected.
- **Fine-tuning.**
  - Warm start from the locked `best.tar`.
  - A copy of the locked config, with the same trainable parts. Training list: the locked corpus's training list
    plus the supplementary training list repeated 3 times (about 50/50), with a merged localization CSV.
  - 60 000 optimizer steps, AdamW, lr 1e-4 with cosine decay to 1e-6, the locked config's effective batch (use
    gradient accumulation on one GPU), seed 2024.
  - Checkpoint every 10 000 steps; the last one is the new teacher.
- **Gates:**
  - **(a)** original synthetic test (standard protocol: n = 5000, SNR U[5, 20] dB, held-out C2 speech and noise
    lists) ≤ 20.06° (the locked model's 19.56° + 0.5°);
  - **(b)** lower angle error than the locked model on the supplementary test set;
  - **(c)** on the dEchorate ID twins (stage 1 protocol), for **each of A0 and A1**: raw error ≤ 25° and
    within-microphone r ≥ 0.6. Report the BUT ID twins next to the locked model as well; they must not be worse.
    **If (c) fails, E1 and E2 are not run**: report and stop.

## Stage 3: E0 and the training filter (released with stage 2)

- **E0 (evaluation only).** The new teacher and the locked model, on the ID twins and the ID measured RIRs,
  same tables as 1.4. Expected: the teacher on the ID twins comes close to its synthetic error, and the collapse
  on the measured RIRs remains.
- **Teacher-reliability filter, training pairs only.** Drop an ID pair from training if the new teacher's per-RIR
  median prediction on its twin is more than 20° from the true angle. Also drop the 23 pairs of
  `stage1/tables.md` T6 (amendment 4). Report the drops per room × source. **Test
  sets are not filtered by teacher error**; the fidelity criterion below compares the student with the teacher
  on the same RIRs.
- **σ** for L_emb and L_trunk: recompute with the new teacher on 2000 twin clips of the ID training pairs.

Report `reports/id-distill/stage3.md`, then **stop** (stop point 2).

## Stage 4: E1, new sources in known rooms (dEchorate ID only)

- **Data.** dEchorate ID pairs only (all arrays that have ID positions), after the training filter.
- **Folds.**
  - List all pairs of dEchorate sources with ID RIRs.
  - Keep the pairs whose true angles differ by at least 10° (median over shared positions) at **at least 3
    shared ID microphone positions per array** on at least one array.
  - From those, choose up to **6 pairs** such that every source is held out as evenly as possible, taking the
    first valid choice in lexicographic order.
  - Write `reports/id-distill/e1_folds.json` before training.
  - In each fold the two held-out sources are absent from training in every configuration and on every array.
- **Training (each arm, each fold).**
  - 5 000 optimizer steps, AdamW, lr 1e-4 cosine to 1e-6, effective batch 4, seed 2024. Checkpoints at 2 500
    (monitoring) and 5 000 (**judged**).
  - 50 % synthetic replay, drawn from the new teacher's training mix (original corpus and supplementary).
  - Teacher and student start from the **new** teacher. Heads and FiLM generators frozen, FiLM applied, BatchNorm
    in eval mode.
  - D: L_KL (τ = 2) + L_emb + L_trunk on all real pairs. L: the original localization losses with the true labels.
- **Units.** Fold × array, for each array with at least 3 microphone positions where both held-out sources are ID.

## Stage 5: E2, new rooms (dEchorate ID + BUT ID), exploratory

- **Exploratory:** reported without a verdict (amendment 5).
- **Folds.** **C236** and **L212** held out in turn (the BUT rooms with at least 3 ID microphone positions and at
  least 2 ID source positions). There is no dEchorate fold.
- **Training per fold.** All ID pairs of the other rooms, after the training filter. The real half of every batch
  is drawn **equally from each training room**, with dEchorate counting as one room (sampling with replacement
  inside a room).
- Arms, steps, replay and frozen parts as in E1.
- **Units.** One per fold (the held-out room).

## Evaluation (every run, at 2 500 and 5 000)

dEchorate protocol on the fold's held-out ID RIRs, measured:

- **Errors.** Raw angle error (clip level and per-RIR median), folded angle, distance, edge fraction.
- **Ordering.** Pairwise order accuracy and within-microphone r on per-RIR medians, as in the cross-validation
  (pairs ≥ 10° apart at the same microphone position).
- **Metadata swap.**
  - E1: swap between arrays within the same configuration.
  - E2: give each held-out RIR the room metadata of another room of the fold's training set (fixed, seeded choice).
- **References on the same RIRs:**
  - E1: training-source constant per microphone position (median of the fold's training labels there).
  - E2: training-label constant (median of all the fold's training labels), angle and distance.
  - The locked model and the new teacher on the measured RIRs (zero-shot).
  - The **new teacher on the twins of the same RIRs** (the ceiling).
- **Memorisation.** Raw error on the fold's training pairs.
- **Synthetic guard.** The fixed 1 000-RIR subset; the new teacher on the same subset next to it.

## Verdicts (judged checkpoint; fixed in advance)

**Unit correct:** the held-out sources are ordered correctly at the majority of the unit's microphone positions.

**Fidelity in a unit:** both of these hold:
- the student's within-microphone r on measured input ≥ 0.8 × the teacher-on-twin within-microphone r on the
  same RIRs;
- the student's raw error ≤ the teacher-on-twin raw error + 10°.

A unit **counts for fidelity** only if the teacher-on-twin within-microphone r is ≥ 0.5 in that unit. The fidelity
criterion below needs at least 6 counted units. Units that don't count are reported separately.

**E1, the framework works** (per arm) if all of these hold:
- at least 75 % of units correct;
- mean within-microphone r ≥ 0.5;
- raw error below the training-source constant in at least 75 % of units;
- fidelity in at least 75 % of the counted units (at least 6 counted units);
- synthetic guard ≤ new teacher + 2°.

**E2** is exploratory (amendment 5). Report per fold and arm whether the held-out sources are ordered correctly,
the within-microphone r, the raw error against the training-label constant, and the synthetic guard. No verdict.

**D better than L:** D's within-microphone r higher in at least 75 % of units, and a mean difference ≥ 0.2.
Otherwise "neither better" (or "L better" by the same rule).

**Partial:** some but not all criteria of an arm met. Report which.

## Stage 6: learning curve (only on the author's go-ahead)

Only if E1 or E2 is positive. Number of training rooms or source positions against held-out performance. The
planner writes the details then.

## Reports

- `reports/id-distill/stage1.md`, `stage2.md`, `stage3.md`, `e1.md`, `e2.md`. Each has:
  - the verdict lines at the top;
  - per-unit tables, a pooled table and the references;
  - commands and commit;
  - W&B run names.
- Per-RIR prediction CSVs stay under `/storage/reie/experiments/id-distill/`.
