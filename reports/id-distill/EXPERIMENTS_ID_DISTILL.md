# Distillation on in-distribution data only

For the worker. Written 2026-12-16 by the planner, agreed with the author. Follows the distillation pilot
(`reports/distill/`), D-big (`reports/distill-big/`), the cross-validation (`reports/distill-cv/`) and the learning
curve (`reports/data-limit/report_6fold.md`). Everything not stated here is as in
`reports/distill/EXPERIMENTS_DISTILL.md`, its `ANSWERS.md`, and `reports/distill-cv/EXPERIMENTS_DISTILL_CV.md`.

**This plan runs in stages with stop points (after stages 1 and 1b, after E1, after D-clean, after D-diff and after L-full). `QUEUE.md` lists only the stages the author has released. Do
not start a stage that `QUEUE.md` does not list.**

## Amendments 2026-12-16, after stage 1 (agreed with the author)

Stage 1 (`stage1.md`, commit 991ed6c) showed three things:
- the in-distribution set is the same 685 A0/A1 pairs used before, plus 37 BUT RIRs;
- the teacher's twin failures are concentrated at near-endfire positions (A0 × S8 3.5°, A1 × S8 177.2°, A0 × S1 13.9°);
- the locked model localizes the in-distribution BUT measured RIRs zero-shot reasonably well (31.2° raw, within-microphone r 0.77, 37 RIRs).

Changes:
1. **New stage 1b** (evaluation only) before stage 2: synthetic error by angle, and re-simulated twins with room
   height and RT60 inside the corpus range. Then stop point 1b.
2. *(Replaced by amendments B1–B2: stage 2 is not run.)* **Gate (c) of stage 2 is a number:** the new teacher on the dEchorate ID twins, for **each of A0 and A1**, raw
   error ≤ 25° and within-microphone r ≥ 0.6. If it fails, E1 and E2 are not run; report and stop.
3. **Fidelity** counts only units where the teacher-on-twin within-microphone r is ≥ 0.5 (see Verdicts).
4. **The 23 pairs of `stage1/tables.md` T6** (twin's strongest peak is a reflection) are dropped from **training**
   and kept in the **test** sets. Testing uses only the measured RIR and the label.
5. **E2 is exploratory:** folds C236 and L212 only (no dEchorate fold), arms D and L, reported without a verdict.

## Amendments B, 2026-12-16 evening, after stage 1b (agreed with the author; they replace amendment 2)

Stage 1b (`stage1b.md`, commit b06dad2) showed three things:
- The teacher's twin failures sit in 3 of the 14 array × source cells: A0 × S8, A1 × S8 and A0 × S1. No room
  height or RT60 change removes them.
- In the other 11 cells, putting the twin's room height and RT60 into the corpus range (variant HT) makes the
  teacher clearly better (without S8: 28.2° → 21.5°).
- The model is not weak at endfire in general.

Changes:
- **B1. No teacher fine-tuning.** Stage 2 is **not run**.
  - **Metadata is clamped into the corpus range** instead: room height = max(height, 2.5 m) and
    RT60 = max(RT60, 0.2 s), for the teacher **and** the student, in training and in testing.
  - The teacher's input is the **HT twin** already simulated in stage 1b. The student's input is the measured
    RIR.
  - The teacher is the **locked model** throughout.
  - BUT rooms are already in range; if any value is not, clamp it the same way and say so.
- **B2. Gate (c) is replaced by a data gate (stage 3).** After the training filters (T6 pairs out; teacher on the
  HT twin > 20° out), every E1 fold must keep **at least 3 training sources per array with at least 10 pairs
  each**. Otherwise write BLOCKED with the counts and stop.
- **B3. New stage 1c (evaluation only):** a position-shift test of the failing cells, and the locked model
  zero-shot on the measured RIRs with clamped metadata.
- **B4. E1 uses the six folds of the earlier cross-validation** (`reports/distill-cv/folds.json`), so E1
  compares directly with it. E1 adds a fixed **hypothesis criterion** (see Verdicts).
- **B5. Order:** stage 1c → stage 3 → E1 → stop. E2 (exploratory) only after review.

## Amendments C, 2026-12-18, after E1 (agreed with the author)

E1 (`e1.md`, commit 0128a63) gave these verdicts:
- teacher-noise hypothesis not supported;
- D partial, L partial;
- D against L "neither better" (D's r higher in 5 of 12 units, mean difference +0.35).

Two observations need more runs before they can be claimed:
- **L reverses held-out pairs much more often.** Units with r ≤ −0.5: L 5 of 12, D 1 of 12.
- **Single runs are noisy.** Per-unit r of L changed by up to 1.45 between the cross-validation and E1.

Changes:
- **C1. New stage 4b:** E1 repeated with two more training seeds (2025, 2026), arms D and L, all six folds.
  Everything else is identical to E1.
- **C2. Two fixed claims, judged on the new seeds only.** The reversal claim was suggested by seed 2024, so seed
  2024 does not count toward any verdict of 4b. See stage 4b.
- **C3. E2** (exploratory) runs after stage 4b, with the batch-balancing change in stage 5.

## Amendments D, 2026-12-18 noon (agreed with the author; written while stage 4b runs)

- **D1. New stage 6, D-clean:** distillation as a pure "cleaning" front end.
  - The student is trained **only up to the trunk**, with **only the trunk loss** (no L_KL, no L_emb).
  - The localization embedding layers, the heads and all FiLM generators are frozen.
- **D2. D-clean runs right after E2**, with the training seeds 2024, 2025 and 2026, and is compared with arm D of
  the same seeds (E1 and stage 4b).
- **D3. Its claims are fixed now,** before any stage 4b or D-clean result, so all three seeds count.
- **D4. The old stage 6** (learning curve) becomes **stage 7**, still only on the author's go-ahead.

## Amendments E, 2026-12-20 (agreed with the author)

- **E1. New stage 8, D-diff.** D plus one new loss on pairs of training sources at the same microphone: the
  student's embedding *difference* between the two must match the teacher's difference on their twins.
  - The per-microphone offset cancels in the difference, so it cannot be memorised. What remains is how the
    embedding changes with source direction, the signal that generalizes.
  - Difference matching was chosen over a contrastive loss. dEchorate repeats each position over 11
    configurations and 5 nearby microphones, so a contrastive loss would push apart recordings that should look
    alike, and it would not keep the embedding geometry that the frozen heads read.
- **E2. Seeds 2024–2026, compared with arm D** of the same seeds (E1, stage 4b). Claims are fixed in stage 8,
  before any D-diff result.
- **E3. Later:** L-full and D-full (heads trainable) may follow as a separate stage, not part of this release.

## Amendments F, 2026-12-21, after D-diff (agreed with the author)

- D-diff (`ddiff.md`, commit 0081544): E-A, E-B and E-C not shown, E-D "not worse". It is closed; D-full is not
  run.
- **F1. New stage 9, L-full:** arm L with the **whole model trainable**, including the angle and distance heads,
  their FiLM layers and all FiLM generators. It is the "fine-tune everything with the true labels" baseline, and
  is compared with L and D of the same seeds.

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
   (Stage 2, which would have made a new teacher checkpoint, is not run: amendment B1. The teacher is the
   locked model.)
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

## Stage 1c: position-shift test and clamped zero-shot (evaluation only, amendment B3)

No training. Locked model. Code under `scripts/id_distill/`. Report: `reports/id-distill/stage1c.md`.

### 1c.1 Position-shift test

Question: are the failing cells unlucky single positions, or a bad region of the room?

- **Cells.**
  - Failing: A0 × S8, A1 × S8, A0 × S1.
  - Controls: A0 × S2 and A1 × S3 (HT twin error 8.0° and 4.9°).
  - For each cell, use the array's **middle microphone** and the cell's source, at the stored dEchorate positions.
- **Rooms.** The dEchorate room size with height 2.5 m.
  - RT60 ∈ {0.2, 0.4, 0.6} s × 3 absorption-weight draws (seeds 1–3, the corpus's absorption sampling).
  - That's 9 rooms per position, simulated with the twin generator.
- **Positions per cell:**
  - unshifted;
  - **source** moved by d ∈ {0.1, 0.25, 0.5} m along +x, −x, +y and −y (12 positions);
  - **microphone** moved the same way (12 positions).

  Keep only shifted positions that still pass R2–R10 of stage 1, and list the dropped ones (for S8, a −y shift
  puts the source behind the microphone).
- **Evaluation.** 10 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`,
  `reie_train_noise.txt`, metadata of the simulated room.
- **Per position:** true angle, median raw error over all clips of its 9 rooms, folded error, flip rate. A
  position is **bad** if its median raw error is > 60°.

**Readings (fixed in advance), per failing cell:**
- **Not reproduced:** the unshifted position is not bad in these rooms. Report it and stop reading that cell.
- **Isolated position:** of the shifts with d ≥ 0.25 m (source and microphone shifts together), at most 25 % are
  bad.
- **Region:** at least 75 % are bad.
- **Mixed:** anything in between.

Report the controls' share of bad positions next to them. Include one small plot per cell: error against shift,
separately for source and microphone, x and y.

### 1c.2 Clamped zero-shot on the measured RIRs

The locked model on all 685 dEchorate ID **measured** RIRs, with the clamped metadata of amendment B1 (dEchorate
protocol: 20 clips per RIR, SNR 20 dB, seed 42, the same lists).
- Same tables as `stage1.md` section 4: raw, folded and distance error, edge fraction, within-microphone r, order
  accuracy, per array and per array × source.
- Also per configuration, against the stage 1 numbers with the original metadata.
- Descriptive; no verdict.

Write `stage1c.md` and a STATUS line, then **continue with stage 3** (no stop here).

## Stage 2: extend the teacher — NOT RUN (amendment B1)

Kept for the record. Metadata clamping (amendment B1) replaces it.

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

## Stage 3: training data for E1 (amendments B1, B2)

- **HT pair files.** Build training pairs from the measured RIR and its **HT twin** (from stage 1b), with clamped
  metadata.
  - Use the procedure of `scripts/twin_adapt/build_pair_files.py` (same direct-peak alignment and scaling).
  - Positions are unchanged, so the alignment shifts should equal those of the stored pairs. Report any that
    differ.
  - Write the new pair files to a new folder; never overwrite the stored pairs.
- **Teacher-reliability filter, training pairs only.** Drop a pair if the **locked model's** per-RIR median
  prediction on its HT twin (clamped metadata; stage 1b protocol, so the stage 1b HT predictions can be reused)
  is more than 20° from the true angle. Also drop the 23 pairs of `stage1/tables.md` T6. **No source is excluded
  by name:** S8 pairs that pass stay in training. Test sets are not filtered.
- **Per fold** of `reports/distill-cv/folds.json`: kept and dropped pairs per source × array, next to the
  counts of the earlier cross-validation (`folds.json` `kept_by_source_array`).
- **Data gate (B2):** every fold keeps at least 3 training sources per array with at least 10 pairs each.
  Otherwise write BLOCKED with the table and stop.
- **σ** for L_emb and L_trunk: recompute with the locked model on 2000 HT-twin clips of the filtered training
  pairs (all folds together).

Write `reports/id-distill/stage3.md` and a STATUS line. If the gate passes, **continue with E1**.

## Stage 4: E1, new sources in known rooms (dEchorate ID only)

- **Data.** The filtered HT pairs of stage 3 (dEchorate A0/A1), with clamped metadata.
- **Folds (B4).** The six folds of `reports/distill-cv/folds.json`: held-out pairs S0+S1, S0+S2, S1+S2, S3+S6,
  S3+S7, S6+S7.
  - In each fold, the two held-out sources are absent from training in every configuration and on both arrays.
  - All other sources whose pairs pass the stage 3 filters are in training (S8 included if any pass).
  - Copy the fold list to `reports/id-distill/e1_folds.json`, with the stage 3 counts.
- **Teacher and student.** Both start from the **locked model**. The teacher hears the HT twin and the student
  the measured RIR, both with clamped metadata. Synthetic replay comes from the locked corpus.
- **Test sets.** All measured ID RIRs of the held-out sources on A0 and A1, with clamped metadata, not filtered.
  The teacher ceiling is the locked model on their HT twins.
- **W&B.** Group `id-distill`, runs `e1-f<k>-<arm>`.
- **Order.** D and L of fold 1, then fold 2, and so on. Update `reports/id-distill/e1_interim.md` after every
  fold.
- **Training (each arm, each fold).**
  - 5 000 optimizer steps, AdamW, lr 1e-4 cosine to 1e-6, effective batch 4, seed 2024. Checkpoints at 2 500
    (monitoring) and 5 000 (**judged**).
  - 50 % synthetic replay, drawn from the locked corpus (amendment B1).
  - Teacher and student start from the **locked model** (amendment B1). Heads and FiLM generators frozen, FiLM
    applied, BatchNorm in eval mode.
  - D: L_KL (τ = 2) + L_emb + L_trunk on all real pairs. L: the original localization losses with the true labels.
- **Units.** Fold × array, for each array with at least 3 microphone positions where both held-out sources are ID.

## Stage 4b: E1 seed replicates (amendments C1, C2)

- **Runs.** E1 exactly as run (same folds, filtered HT pairs, σ, clamped metadata, steps, schedule, replay,
  frozen parts, evaluation clips: seed 42 on the test side), with the training seed `--seed 2025` and
  `--seed 2026`.
  - 2 seeds × 6 folds × 2 arms = **24 runs**.
  - Two single-GPU runs in parallel, effective batch 4.
  - W&B group `id-distill`, runs `e1s-f<k>-<arm>-s<seed>`.
  - Outputs under `/storage/reie/experiments/id-distill/e1-seeds/`.
- **Order.** Seed 2025 for all folds (D and L), then seed 2026. Update `reports/id-distill/e1_seeds_interim.md`
  after every run.
- **Per run:** the same unit table as E1 (step 2 500 for monitoring, step 5 000 judged).

### Definitions (per unit, judged step 5 000)

- **Seed-mean r:** the mean of the unit's within-microphone r over the **two new seeds**.
- **Reversal:** a (unit, seed) run with within-microphone r ≤ −0.5. Each arm has 24 runs (12 units × 2 new
  seeds).

### Claims (fixed in advance; new seeds only)

**Claim 1 — D better than L** (the plan's rule, on seed-means). Both of these hold:
- D's seed-mean r is higher than L's in **at least 9 of 12 units**;
- the mean over units of (D − L) seed-mean r is **≥ 0.2**.

"L better" is the mirror rule. Otherwise **"neither better"**.

**Claim 2 — D reverses less than L.** All three of these hold:
- D has **at most half** as many reversals as L (out of 24 runs each);
- L has **at least 4** reversals;
- D has **fewer reversals than L in each of the two new seeds separately**.

Otherwise **"not shown"**. The mirror rule ("L reverses less") is reported the same way.

### Also reported (descriptive, no verdict)

- **Per seed** (2024, 2025, 2026), for each arm, the E1 framework criteria: units correct, mean r, raw error
  below the constant, fidelity, guard.
- **Per unit** and arm: r in each of the three seeds, its mean and range (max − min). Also the median range over
  units, as the run-to-run noise.
- **Pooled over all three seeds,** per arm: raw error, edge fraction, mean r, units correct (out of 36), reversals
  (out of 36). Next to these, the zero-shot, the twin ceiling and the training-source constant.

Write `reports/id-distill/e1_seeds.md` with the two claims at the top.

## Stage 5: E2, new rooms (dEchorate ID + BUT ID), exploratory

- **Exploratory:** reported without a verdict (amendment 5).
- **Released after the E1 review; runs after stage 4b (amendments B5, C3).** Teacher = locked model; teacher input = the BUT twins
  (already in range); clamping as in B1 if any value is out of range.
- **Folds.** **C236** and **L212** held out in turn (the BUT rooms with at least 3 ID microphone positions and at
  least 2 ID source positions). There is no dEchorate fold.
- **Training per fold.** All ID pairs of the other rooms, after the training filter.
  - The training filter is the same as in E1: drop a pair if the locked model's per-RIR median error on its twin
    is above 20°, and drop the 3 BUT pairs of `stage1/tables.md` T6.
  - BUT pair files: build them like the dEchorate HT pairs (anchor at the direct-sound sample; clamping only if a
    value is out of range).
- **Batch balance (amendment C3, replaces "equally from each room").** The BUT rooms have only 2–16 pairs. So the
  real half of every batch is drawn **50 % from the dEchorate pairs and 50 % from the fold's BUT training pairs**,
  uniform over pairs within each part.
- Arms, steps, replay, σ (`sigma_HT.pt`), frozen parts and training seed (2024) as in E1.
- **Units.** One per fold (the held-out room).
- **Extra reference.** The locked model zero-shot on the held-out room's measured RIRs. This room type is where
  zero-shot already works (stage 1: L212 r 0.93), so report whether adaptation keeps or loses that.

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
  - The locked model on the measured RIRs (zero-shot), with clamped metadata.
  - The **locked model on the HT twins of the same RIRs** (the ceiling).
  - E1 only: the same unit's numbers from the earlier cross-validation (`reports/distill-cv/unit_table.csv`).
- **Memorisation.** Raw error on the fold's training pairs.
- **Synthetic guard.** The fixed 1 000-RIR subset; the locked model on the same subset next to it.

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
- synthetic guard ≤ locked model + 2°.

**E1, the teacher-noise hypothesis is supported** (per arm, amendment B4) if both of these hold, against the same
arm in the earlier cross-validation, on all 12 units:
- mean within-microphone r at least **0.15 higher** than in the cross-validation (D 0.36 → ≥ 0.51; L 0.36 →
  ≥ 0.51);
- at least as many units correct (D ≥ 8 of 12; L ≥ 9 of 12).

Report the per-unit differences and the sign count. If neither arm meets this, write **"not supported"**.

**E2** is exploratory (amendment 5). Report per fold and arm whether the held-out sources are ordered correctly,
the within-microphone r, the raw error against the training-label constant, and the synthetic guard. No verdict.

**D better than L:** D's within-microphone r higher in at least 75 % of units, and a mean difference ≥ 0.2.
Otherwise "neither better" (or "L better" by the same rule).

**Partial:** some but not all criteria of an arm met. Report which.

## Stage 6: D-clean, distillation as a cleaning front end (amendments D1–D3)

**Idea.** D gets the teacher's *answer* per recording (L_KL), which lets it memorise positions. D-clean is never
shown an answer. It only has to make its trunk output on the measured clip match the teacher's trunk output on the
twin. The frozen rest of the network then turns that into an angle and distance, as it does for simulated input.

### What trains

- **Trainable:** everything **up to and including the last CTF trunk layer** (`ctf_layers[-1]`), plus the
  modules that only feed the synthetic reconstruction losses, **exactly as trainable in D** (decoders and
  branches).
- **Frozen (new compared with D):** every module between the trunk output and `angle_fc1` on the localization
  path. That is `embedding_1dconv.*` (attention pooling, convolutions, BatchNorm), `film_conditioner.*` and any
  other module there.
- **Frozen as in D:** the heads (`angle_fc*`, `radius_head`, `film_angle_*`, `film_radius`) and all FiLM
  generators. `embedding_1dconv.bn1` stays in eval mode.
- **Check:** the script asserts that no parameter downstream of `ctf_layers[-1]` on the localization path is
  trainable. Report the trainable and frozen parameter counts next to D's, and the list of newly frozen tensors.

### Losses

- **Real clip:** **λ · L_trunk** only, with the E1 definition: mean over (frequency, frame, channel) of
  |H_student − H_teacher| / σ_channel, where H is the output of `ctf_layers[-1]`, the teacher (locked model) hears
  the HT twin, the student the measured clip, and σ comes from `sigma_HT.pt`.
- **Synthetic clip (50 % replay):** unchanged, the original losses with weights 1.
- **Monitored only, not trained:** L_KL (τ = 2, angle + distance) and L_emb, logged every 100 steps on the
  training pairs, so we see whether trunk matching carries over to the answer.

### λ (fixed before the first D-clean run, from E1 logs only)

In D the real clip's pull is L_KL + L_emb + L_trunk. With only L_trunk at weight 1, D-clean's real data would pull
weaker. So λ is set to keep the starting real-loss magnitude of D:
- From the **E1 arm-D runs (seed 2024, all six folds)**, take the logged `real_kl`, `real_emb` and `real_trunk`
  over **steps 0–500**.
- **ratio** = mean(real_kl + real_emb + real_trunk) / mean(real_trunk), pooled over the six folds.
- **λ** = the value in {1, 2, 4, 8} nearest to the ratio on a log scale (1 if the ratio is below 1.41).
- Write λ, the ratio and the per-fold numbers into `reports/id-distill/dclean_preflight.md`, and push them
  **before** the first D-clean run.
- If the E1 logs don't hold these terms, use the first 500 steps of a 500-step D run of fold 1, seed 2024, and
  say so.

### Pre-flight (no result yet)

- 50-step smoke test of fold 1, seed 2024.
  - At step 0 the student equals the teacher: report L_trunk on 20 training pairs. It is the measured-vs-twin gap
    and must be > 0. Report the same on 20 twin-vs-twin pairs, which must be ≈ 0.
  - Confirm that the gradient reaches the encoder and is zero for every frozen tensor.
- Commit the claim rules below in code, then push, before the first result.

### Runs

- Six folds of E1 × training seeds **2024, 2025, 2026** = **18 runs**.
- Everything else exactly as E1: filtered HT pairs, clamped metadata, 5 000 steps, AdamW lr 1e-4 cosine to 1e-6,
  effective batch 4, replay, checkpoints at 2 500 (monitoring) and 5 000 (judged).
- W&B group `id-distill`, runs `dclean-f<k>-s<seed>`. Outputs under `/storage/reie/experiments/id-distill/dclean/`.
- Order: seed 2024 for all folds, then 2025, then 2026. Two single-GPU runs in parallel.
- Update `reports/id-distill/dclean_interim.md` after every run.

### Evaluation

As in E1, on the same held-out measured ID RIRs (clamped metadata, 20 clips per RIR, SNR 20 dB, seed 42), steps
2 500 and 5 000. In addition, the **held-out cleaning gap** on the same test RIRs: L_trunk, L_emb and L_KL between
the model on the measured clip and the locked model on its HT twin. This is computed for zero-shot, D (each seed)
and D-clean (each seed), and directly measures whether the cleaning carries over to unseen sources.

### Claims (fixed in advance; all three seeds; judged step 5 000; compared with arm D of the same seeds)

Seed-mean r is the mean of a unit's within-microphone r over seeds 2024–2026. A reversal is a (unit, seed) run
with r ≤ −0.5; each arm has 36 runs.

- **Claim C1 — D-clean better than D:** D-clean's seed-mean r is higher in **at least 9 of 12 units**, and the
  mean over units of (D-clean − D) seed-mean r is **≥ 0.2**. "D better" is the mirror rule. Otherwise **"neither
  better"**.
- **Claim C2 — D-clean not worse than D:** the mean over units of (D-clean − D) seed-mean r is **≥ −0.05**, **and**
  D-clean's units correct, summed over the three seeds (out of 36), are at least D's minus 2. Otherwise **"worse"**.
- **Claim C3 — D-clean reverses less than D:** D-clean has **at most half** of D's reversals, D has **at least 4**,
  and D-clean has fewer than D in at least 2 of the 3 seeds. If D has fewer than 4 reversals: **"not testable"**.
  Otherwise **"not shown"**.

### Also reported (descriptive)

- Per seed, D-clean's E1 framework criteria: units correct, mean r, raw error below the constant, fidelity,
  guard.
- Per unit: r for each seed, for D and D-clean.
- Pooled over the three seeds: raw error, edge fraction, mean r, units correct, reversals, memorisation (raw on
  training pairs) and the held-out cleaning gap, for D-clean, D and L. Next to these, the zero-shot, the twin
  ceiling and the training-source constant.

Write `reports/id-distill/dclean.md` with C1–C3 at the top.

## Stage 8: D-diff, matching embedding differences (amendments E1, E2)

Everything not stated here is exactly as arm D of E1 and stage 4b: the six folds of `e1_folds.json`, the filtered
HT pairs, clamped metadata, `sigma_HT.pt`, 5 000 steps, AdamW lr 1e-4 cosine to 1e-6, effective batch 4, 50 %
synthetic replay, frozen parts, the teacher (the locked model on the HT twins), and the evaluation.

### Training pairs of pairs

- **A training pair of pairs** is two recordings A and B from the fold's filtered training pairs with the **same
  wall configuration, array and microphone** and **different sources**.
- **Sampling:** draw A uniformly over the training recordings that have at least one partner, then B uniformly
  among A's partners. Report per fold how many training recordings have no partner (they are never drawn as A,
  only possibly as B) and the number of distinct (A, B) source combinations per microphone.
- **Shared signal:** A, B and their two twins use the **same speech segment and the same noise segment**. The
  noise gain is computed for A exactly as D computes it, and the same gain is applied to B and both twins. So
  the difference between A and B comes only from their room responses.

### Loss

- **D's three losses, unchanged,** on each of A and B (L_KL with τ = 2, L_emb, L_trunk, weight 1, averaged over
  the two clips as D averages over a micro-batch).
- **New:** L_diff = mean over the 96 embedding dimensions of ((Δs − Δt) / σ_Δ)², where:
  - Δs = z_student(A) − z_student(B) on the measured clips;
  - Δt = z_teacher(twin A) − z_teacher(twin B);
  - z is the same embedding tap that L_emb uses (`taps.z`);
  - σ_Δ is the per-dimension standard deviation of Δt over 2 000 teacher pairs of pairs drawn from the
    training pairs of all folds (saved as `sigma_diff_HT.pt`).
- Real micro-batch loss = D's losses + **λ · L_diff**.

### Batches

- Micro-batches alternate: one **real** micro-batch (the pair A, B with their twins for the teacher), then one
  **synthetic** micro-batch of two clips with the original losses.
- With 2-step accumulation, each optimizer step sees 2 real and 2 synthetic clips: effective batch 4, half real,
  as in D.
- The real and synthetic terms must carry the same relative weight per optimizer step as in D. Report how this
  is done in code.

### λ (fixed before the first D-diff run)

- Run a **500-step pre-flight** of fold 1, seed 2024, with the D-diff sampler and **λ = 0** (L_diff computed and
  logged, not trained).
- **ratio** = mean(real_emb) / mean(real_diff) over steps 0–500.
- **λ** = the value in {0.5, 1, 2, 4, 8} nearest to the ratio on a log scale.
- Also at step 0: L_diff with the student on the **twins** (it must be ≈ 0) and on the measured clips (> 0), on
  50 pairs of pairs. Confirm that the frozen tensors stay unchanged.
- Write λ, the ratio, these checks and σ_Δ's summary to `reports/id-distill/ddiff_preflight.md`. Push it **and
  the claim rules below in code** before the first D-diff run.

### Runs

- Six folds × seeds **2024, 2025, 2026** = **18 runs**, seed 2024 first, two single-GPU runs in parallel.
- W&B group `id-distill`, runs `ddiff-f<k>-s<seed>`. Outputs under `/storage/reie/experiments/id-distill/ddiff/`.
- Update `reports/id-distill/ddiff_interim.md` after every run.

### Evaluation

As in E1 (held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, seed 42; steps 2 500 for
monitoring and 5 000 judged), plus:
- the **held-out cleaning gap** of stage 6 (L_trunk, L_emb, L_KL against the locked model on the HT twins);
- the **held-out difference gap**: L_diff on pairs of the two held-out sources at the same configuration and
  microphone, with D's value for the same seed next to it.

### Claims (fixed in advance; judged step 5 000; against arm D of the same seed)

- **E-A, cleaner embedding:** the pooled held-out L_emb is **at most 0.8 × D's**, in **each** of the three seeds.
- **E-B, better ordering:** D-diff's seed-mean within-microphone r is higher than D's in **at least 9 of 12
  units**, and the mean over units of the difference is **≥ +0.2**. Otherwise "not shown".
- **E-C, lower angle error:** the pooled clip-level raw angle error is **at least 3° below D's**, in **each** of
  the three seeds.
- **E-D, not worse than D:** all three of these hold:
  - the mean over units of the seed-mean r difference is ≥ −0.05;
  - units correct summed over the three seeds are at least D's minus 2;
  - the raw angle error pooled over the three seeds is at most D's + 2°.

  Otherwise **"worse"**.

### Also reported (descriptive)

- Per seed: raw and folded angle, distance, edge fraction, mean r, units correct, reversals, memorisation and
  synthetic guard, for D-diff next to D.
- Per unit: r for each seed, for D-diff and D.
- The held-out cleaning gap and difference gap for zero-shot, D and D-diff.

Write `reports/id-distill/ddiff.md` with claims E-A to E-D at the top.

## Stage 9: L-full, the whole model trained on the true labels (amendment F1)

Everything not stated here is exactly as arm L of E1 and stage 4b: the six folds of `e1_folds.json`, the same
filtered HT pair list (L uses the measured RIRs and labels only), clamped metadata, 5 000 steps, AdamW lr 1e-4
cosine to 1e-6, effective batch 4, 50 % synthetic replay with the original losses, the measured clips trained with
the original localization losses against the true labels, and the evaluation.

- **What trains:** every parameter, including `angle_fc*`, `radius_head`, `film_angle_1`, `film_angle_2`,
  `film_radius` and all FiLM generators (`film_conditioner` and the backbone's FiLM). `embedding_1dconv.bn1` and
  every other BatchNorm stay in **eval mode** (statistics frozen, as in L; their affine parameters train).
- **Check:** report the trainable parameter count next to L's, and assert that no parameter is frozen except
  BatchNorm statistics.
- **Runs:** six folds × seeds **2024, 2025, 2026** = **18 runs**, seed 2024 first, two single-GPU runs in
  parallel. W&B group `id-distill`, runs `lfull-f<k>-s<seed>`. Outputs under
  `/storage/reie/experiments/id-distill/lfull/`. Update `reports/id-distill/lfull_interim.md` after every run.
- **Evaluation:** as in E1, plus the held-out cleaning gap of stage 6 (for comparison with D; L-full has no
  teacher in training).
- Put the claim rules below in code and push them before the first L-full result.

### Claims (fixed in advance; judged step 5 000; seeds 2024–2026; against L and D of the same seeds)

Seed-mean r is the mean of a unit's within-microphone r over the three seeds; a reversal is a (unit, seed) run
with r ≤ −0.5 (36 runs per arm).

- **F-A, L-full better than L:** L-full's seed-mean r is higher than L's in **at least 9 of 12 units**, and the
  mean difference is **≥ +0.2**. "L better" is the mirror rule; otherwise "neither better".
- **F-B, L-full against D:** the same rule against D: "L-full better", "D better" or "neither better".
- **F-C, L-full reverses more than L:** L-full has **at least 14** reversals (L has 10 of 36) **and** more than L
  in at least 2 of the 3 seeds. Otherwise "not shown".
- **F-D, synthetic guard:** every run's guard ≤ the locked model + 2° on the same subset. Report any run that
  fails it.

### Also reported (descriptive)

- Per seed, for L-full, L and D: raw and folded angle, distance, edge fraction, mean r, units correct, reversals,
  memorisation (raw on the training pairs) and guard.
- Per unit: r for each seed, for L-full, L and D.
- Pooled over the three seeds, next to zero-shot, the fair median, the twin ceiling and the held-out cleaning
  gap.

Write `reports/id-distill/lfull.md` with F-A to F-D at the top.

## Stage 7: learning curve (only on the author's go-ahead)

Only if E1 or E2 is positive. Number of training rooms or source positions against held-out performance. The
planner writes the details then.

## Reports

- `reports/id-distill/stage1.md`, `stage2.md`, `stage3.md`, `e1.md`, `e2.md`. Each has:
  - the verdict lines at the top;
  - per-unit tables, a pooled table and the references;
  - commands and commit;
  - W&B run names.
- Per-RIR prediction CSVs stay under `/storage/reie/experiments/id-distill/`.
