# ID-distill stage 1: in-distribution filter and data report

Plan: `EXPERIMENTS_ID_DISTILL.md`, sections 1.1–1.5. No training was done. Full tables: `stage1/tables.md` (counts, positions, source pairs) and
`stage1/zeroshot.md` (evaluation).

## Result

1. **ID set: 685 of 2310 dEchorate RIRs (arrays A0: 330, A1: 355) and 37 of 1674 BUT RIRs** (C236 16, L212 10, L207 9, Q301 2).
   Arrays A2–A5 are out entirely: their microphones are 1.60–2.54 m from the nearest wall (limit 1.10 m).
2. **The dEchorate ID set is exactly the aligned A0/A1 pair set already in use** (all 685 pairs of `twin-adapt-pairs/dechorate-arr01`).
   For dEchorate, the filter removes only what D-big added (A2–A5).
3. **BUT leaves two E2 rooms** (C236: 4 microphone and 6 source positions; L212: 4 and 4). L207 and Q301 have only 2 ID microphone positions each.
   With dEchorate, E2 has 3 folds, and the dEchorate fold would train on at most 37 real pairs.
4. **The twins match the corpus simulation.** The differences found are in storage and in the pair targets, not in the simulation (section 3).
5. **The locked teacher is poor on the dEchorate ID twins: 42.2° raw, within-microphone r +0.20.** On the BUT ID twins it is good: 11.7°, r +0.98
   (37 RIRs). On measured RIRs it gets 79.1° (dEchorate) and 31.2° (BUT). Much of the dEchorate twin error is left/right flips, mostly on S8 (151.4° raw, 12.5° folded)
   and on S1 at A0 (105.3° / 43.4°). These flips also occur in the configurations whose RT60 is inside the corpus range.

## 1. Corpus envelope

Minimum and maximum over the 100 000 training RIRs. Every quantity comes from corpus metadata (`rir_cfg.npz`); none had to be taken from generator flags.
Checks: 200 random training `.npz` files are identical to it, and the angle and radius in `rir_localization.csv` agree within 3e-5 deg and 2e-6 m.

| quantity | rule | empirical min | empirical max | generator flag | range used |
|---|---|---|---|---|---|
| room width x (m) | R1 | 3.000 | 15.000 | 3–15 | envelope |
| room depth y (m) | R1 | 3.000 | 15.000 | 3–15 | envelope |
| microphone to wall y = 0 (m) | R3 | 0.200 | 1.100 | 0.2 + 0–0.9 | envelope |
| microphone to nearer side wall (m) | R4 | 0.201 | 7.476 | ≥ 0.2 | minimum only |
| microphone height (m) | R5 | 0.800 | 2.000 | 0.8–2.0 | envelope |
| source to nearest plan wall (m) | R7 | 0.300 | 7.375 | `min_dist_to_wall` = **0.3** (not the default 1) | minimum only |
| source height (m) | R8 | 0.500 | 2.200 | 0.5–2.2 | envelope |
| \|source elevation\| (deg) | R9 | 0.000 | 34.999 | ≤ 35 | maximum only |
| horizontal source–microphone distance (m) | R10 | 0.300 | 17.607 | ≥ 0.3, no upper limit | envelope |
| room height (m) | R11 | 2.500 | 6.000 | 2.5–6 | extended: 2.3–6 |
| RT60 (s) | R12 | 0.200 | 1.500 | 0.2–1.5 | extended: 0.12–1.5 |

**The corpus itself does not satisfy R2 and R6 everywhere.** In 13.0 % of the training RIRs the microphone is nearer to a side wall than to y = 0. The generator
then applies its inward half-space to that side wall, so in 3.3 % of the RIRs the source is at or behind the microphone (y difference down to −0.80 m).
R2 and R6 were applied as written, so they are stricter than the corpus. R2 removes nothing, because the trees rotate the nearest wall to y = 0.

## 2. The filter

**Readings I chose** (the plan left these open):
- R1 uses the plan sizes in the rotated frame and the L-shape flag from BUT's metadata (only Room112).
- R10 uses the horizontal distance, which is the generator's radius and the model's distance label.
- R12 for BUT uses the pair files' `RT60`, the room median of the annotations. 8 of the 37 BUT ID RIRs have their own annotated RT60 above 1.5 s.
- R13 for BUT = the pair passes the 2 ms rule **and** its room has a geometry-consistency share ≥ 0.8 (phase1.md, author decision 2).
- BUT's `-T` sessions are candidates, but they repeat positions and are not counted as new ones.

Other facts:
- The recomputed nearest wall is y = 0 for every RIR of the three trees, so **no RIR had to be re-rotated**.
- 22 A0 × S8 candidates were missing from `dechorate-arr01`, which drops sources behind the microphone. I added them from the dEchorate CSV; they fail R6.
  They have no pair file, so R13 was not evaluated for them.

Each cell: first failing rule / all failures. Rules that removed nothing are left out.

| dataset | candidates | ID | R1 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | R11 | R12 | R13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dEchorate | 2310 | **685** | | 1540 / 1540 | | | 22 / 572 | | | | | | | 63 / 148 |
| BUT | 1674 | **37** | 837 / 837 | 701 / 1330 | 0 / 35 | 52 / 939 | 5 / 371 | 15 / 434 | 9 / 465 | 2 / 312 | 0 / 35 | 0 / 496 | 0 / 465 | 16 / 1075 |

- BUT rooms lost to R1: ConferenceRoom2, D105 and E112 (too large), L227 (2.60 m wide), Room112 (L-shaped).
- In the four remaining BUT rooms, 53 RIRs pass R1–R12, and R13 removes 16 of them.
- **No candidate fails only R11 and/or R12**, so the separate evaluation asked for in 1.4 has no RIRs.
- All 685 dEchorate ID RIRs are below the corpus room height (2.355 m against 2.5 m). 395 of them are also below its RT60 minimum.
- By array × source × configuration: `stage1/tables.md`, T1–T3.

### ID positions

| room | ID RIRs | microphone positions | source positions | ID sources at each microphone position |
|---|---|---|---|---|
| dEchorate A0 | 330 | 5 (× 11 configurations) | 7 | 4–7 |
| dEchorate A1 | 355 | 5 (× 11 configurations) | 7 | 4–7 |
| BUT C236 | 16 | 4 | 6 | M18: 4, M19: 3, M22: 4, M29: 5 |
| BUT L212 | 10 | 4 | 4 | M10: 2, M11: 2, M14: 3, M19: 3 |
| BUT L207 | 9 | 2 | 4 | M09: 4, M29: 2 |
| BUT Q301 | 2 | 2 | 2 | M14: 1, M17: 1 (no ordering test possible) |

### dEchorate source pairs

All 21 source pairs differ by at least 10° (median) on both arrays. They share 20–55 ID positions (configuration × microphone) per array. These come from
5 physical microphones, or from 3 for pairs with S8 on A0. The closest pairs are S1–S8 on A0 (11.3°), S0–S7 (14.7° on A0, 17.3° on A1) and S2–S6 on A0 (19.3°).
Full list: `stage1/tables.md`, T5.

### Histograms

![all candidates](stage1/hist_candidates.png)

![ID RIRs](stage1/hist_id.png)

## 3. Twin check

Method: I replayed the twin generator in memory for all samples (same seed and order) and re-simulated all 722 ID twins and 100 random corpus RIRs. No data file was changed.

| item | corpus | twins | same? |
|---|---|---|---|
| simulator | `generate_rir_gpu`, c = 343 m/s | same function | yes; a corpus RIR sent through the twin code path gives the stored RIR within one 16-bit step (3.1e-5) |
| absorption weights | U(0.5, 1) per wall, divided by their maximum | `ABS_WEIGHT_LIMS` = (0.5, 1) × 6 | yes; mean ratio 0.809 (corpus), 0.807–0.808 (twins) |
| RT60 fit tolerance | redraw until the error is ≤ 0.05 s | same, at most 200 draws | yes; largest error 0.050 s (corpus), 0.022 s (A0/A1), 0.002 s (BUT) |
| `att_diff`, `Tmax` | None; Sabine time for 60 dB | same | yes |
| sampling rate | 16 kHz | 16 kHz | yes |
| stored twin = replay | – | all 722 ID twins within 3.1e-5, equal lengths | yes |

Differences:
1. **Amplitude:** twins are peak-normalised, corpus RIRs are stored raw. The data loader and `eval_but.py` divide every RIR by its peak, so this has no effect.
2. **Storage:** twins are 16-bit wav, corpus RIRs are float32 (rounding about 90 dB below the peak).
3. **Position precision:** float64 for twins, float32 for the corpus (no visible effect).
4. **Clipping into the room:** the twin generator moves positions to at least 1 cm inside the room. This changed 369 BUT samples, none of them ID.
5. **RT60 of BUT twins** is the room median, not the pair's own value.
6. **Direct-path target:** the corpus simulates it (`RT60 = 0`). The pair files cut ±2 ms around the peak of the aligned twin, which can include early reflections.
   Applying that cut to 100 corpus RIRs changes the target by 38 % of its energy (median), and in 17 of them the strongest peak is not the direct sound.
7. **Alignment:** `rir_target` in the pair files is shifted, scaled and cropped or padded to the measured RIR. The twins evaluated below are the original ones.

**23 of the 722 ID pairs have a twin whose strongest peak is a reflection, not the direct sound** (15 of them are S6 at A1; list in `stage1/tables.md`, T6). They still pass the 2 ms rule, most of them narrowly
(20 have a residual of 1.6–2.0 ms), so their targets are probably aligned to the wrong peak. I did not remove them, because R13 is fixed.

## 4. Zero-shot evaluation of the locked model

Locked `best.tar`; 20 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`. Twin and measured runs use the same speech and noise.
Each cell: **twin / measured**. Errors are clip-level means; edge fraction, r and order accuracy use per-RIR medians.

| set | RIRs | raw (°) | folded (°) | distance (m) | edge fraction | r(angle) | order accuracy | within-mic r |
|---|---|---|---|---|---|---|---|---|
| all ID | 722 | 40.7 / 76.6 | 17.4 / 39.7 | 0.30 / 0.95 | 0.03 / 0.69 | +0.18 / +0.02 | 0.63 / 0.51 | +0.23 / +0.08 |
| **dEchorate** | 685 | **42.2 / 79.1** | 17.8 / 40.6 | 0.30 / 0.95 | 0.02 / 0.72 | +0.13 / −0.01 | 0.62 / 0.51 | +0.20 / +0.06 |
| A0 | 330 | 47.8 / 78.3 | 21.4 / 41.7 | 0.30 / 0.88 | 0.02 / 0.69 | −0.02 / +0.11 | 0.57 / 0.52 | +0.01 / +0.12 |
| A1 | 355 | 37.0 / 79.8 | 14.5 / 39.6 | 0.30 / 1.01 | 0.03 / 0.75 | +0.30 / +0.02 | 0.67 / 0.50 | +0.31 / +0.02 |
| **BUT** | 37 | **11.7 / 31.2** | 9.3 / 24.1 | 0.36 / 1.07 | 0.11 / 0.08 | +0.98 / +0.78 | 1.00 / 0.64 | +0.98 / +0.77 |
| C236 | 16 | 9.5 / 35.8 | 9.1 / 30.7 | 0.46 / 1.16 | 0.12 / 0.06 | +0.99 / +0.73 | 1.00 / 0.43 | +0.97 / +0.17 |
| L207 | 9 | 16.3 / 27.4 | 7.7 / 16.4 | 0.25 / 0.75 | 0.11 / 0.00 | +0.98 / +0.87 | 1.00 / 0.87 | +0.98 / +0.92 |
| L212 | 10 | 10.9 / 23.5 | 10.6 / 15.7 | 0.25 / 1.21 | 0.00 / 0.20 | +0.99 / +0.89 | 1.00 / 0.83 | +0.99 / +0.93 |
| Q301 | 2 | 12.1 / 50.8 | 11.0 / 47.1 | 0.50 / 1.00 | 0.50 / 0.00 | (2 RIRs) | – | – |

dEchorate per source, raw error (°), twin / measured:

| | S0 | S1 | S2 | S3 | S6 | S7 | S8 |
|---|---|---|---|---|---|---|---|
| A0 | 26.0 / 51.2 | **105.3** / 109.6 | 19.6 / 71.3 | 26.2 / 81.8 | 27.5 / 41.1 | 18.9 / 65.1 | **152.1** / 161.6 |
| A1 | 17.4 / 90.5 | 7.0 / 33.8 | 36.5 / 84.8 | 15.5 / 80.3 | 17.3 / 81.2 | 21.8 / 41.9 | **151.0** / 150.6 |

All metrics per source, per BUT source and per configuration: `stage1/zeroshot.md`.

Extra cuts, not asked for and descriptive only:
- dEchorate without S8: 28.2 / 69.4° raw, within-mic r +0.65 / +0.28 (607 RIRs).
- Twins by RT60: 46.6° below the corpus minimum, 36.3° inside its range (395 and 290 RIRs). Without S8: 32.8° and 22.0° (350 and 257 RIRs).
- The worst configuration on twins is 000000 (RT60 0.14 s): 72.6° raw, 0.97 m.

## 5. For the planner, before releasing stage 2

1. **The E1 data are not new.** The geometry filter keeps the same dEchorate pairs as the A0/A1 cross-validation and learning curve, plus S8. What can differ in E1 is the new teacher,
   the reliability filter and the training settings.
2. **The fidelity criterion is close to empty where the teacher itself fails.** With the locked teacher, the within-microphone r on twins is +0.01 on A0, so "≥ 0.8 × teacher" is met by almost any student.
3. **RT60 is at most part of the teacher's problem.** S8 and A0 × S1 flip on twins, and the twin error stays at 36.3° where RT60 is already in range. Room height is outside the corpus
   for every dEchorate RIR, so these data cannot show how much it contributes.
4. **The stage 3 reliability filter would be severe with the current teacher:** the per-RIR median on the twin is more than 20° off for
   292 of the 685 dEchorate ID pairs and 3 of the 37 BUT pairs. That includes all 78 S8 pairs, all 50 A0 × S1 pairs and 49 of 53 A1 × S2 pairs. Stage 3 will use the new teacher, so this is only a warning.
5. **E2 is small.** It has 3 folds; the C236 and L212 test sets have 16 and 10 RIRs.
6. **The 23 pairs of T6** need a decision: keep them, drop them, or realign them.

## Commands

Run with `/storage/reie/.venv_custom_ssh/bin/python` from the repo root, in this order:

```
scripts/id_distill/envelope.py
scripts/id_distill/id_filter.py
scripts/id_distill/twin_check.py
scripts/id_distill/zeroshot.py trees    # then run, then metrics
scripts/id_distill/stage1_tables.py
scripts/id_distill/stage1_hist.py
scripts/id_distill/zeroshot_tables.py
```

Code: first committed in 4881f4a; the two table scripts came with this report. Hardware: 1 × RTX 6000 Ada. No W&B run (nothing was trained).
The per-candidate table (3984 rows, 1.3 MB) is above the 1 MB limit, so it stays at `/storage/reie/experiments/id-distill/candidates.csv`.
The 722 ID rows are in `stage1/id_rirs.csv`. Per-clip predictions: `/storage/reie/experiments/id-distill/zeroshot/`.
