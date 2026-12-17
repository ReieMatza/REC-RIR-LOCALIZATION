# ID-distill stage 3: training data for E1

Plan: `EXPERIMENTS_ID_DISTILL.md`, stage 3 with amendments B1 and B2. No training.

## Data gate (B2): **PASS**

Every fold keeps at least 3 training sources per array with at least 10 pairs each (the smallest count is 4 sources; without S8 it would still be 3). **468 of 685 pairs are kept.**

| fold | held out | kept | dropped | kept in the cross-validation | sources with ≥ 10 pairs, A0 | A1 | test RIRs A0 / A1 |
|---|---|---|---|---|---|---|---|
| 1 | S0+S1 | 309 | 161 | 246 | S2, S3, S6, S7, S8 | S2, S3, S6, S7 | 105 / 110 |
| 2 | S0+S2 | 305 | 168 | 262 | S3, S6, S7, S8 | S1, S3, S6, S7 | 104 / 108 |
| 3 | S1+S2 | 356 | 122 | 294 | S0, S3, S6, S7, S8 | S0, S3, S6, S7 | 99 / 108 |
| 4 | S3+S6 | 328 | 159 | 240 | S0, S2, S7, S8 | S0, S1, S2, S7 | 102 / 96 |
| 5 | S3+S7 | 313 | 181 | 258 | S0, S2, S6, S8 | S0, S1, S2, S6 | 97 / 94 |
| 6 | S6+S7 | 299 | 195 | 244 | S0, S2, S3, S8 | S0, S1, S2, S3 | 93 / 98 |

All five microphones of both arrays have positions with both held-out sources in every fold, so all 12 units exist. Full counts: `e1_folds.json`.

## Kept and dropped pairs per source × array

The counts are the same in every fold where the source is in training. Cross-validation counts are from `reports/distill-cv/folds.json`.

| source | A0 kept / dropped | A0 kept in CV | A1 kept / dropped | A1 kept in CV |
|---|---|---|---|---|
| S0 | 50 / 5 | 35 | 55 / 0 | 51 |
| S1 | 0 / 50 | 0 | 54 / 1 | 54 |
| S2 | 48 / 1 | 36 | 10 / 43 | 2 |
| S3 | 19 / 34 | 25 | 44 / 2 | 41 |
| S6 | 47 / 2 | 37 | 30 / 20 | 43 |
| S7 | 44 / 0 | 33 | 48 / 0 | 29 |
| S8 | 11 / 19 | excluded | 8 / 40 | excluded |

- **Teacher filter:** 204 pairs have a per-RIR median error above 20° on the HT twin (stage 1b predictions: locked `best.tar`, 20 clips per RIR, SNR 20 dB, seed 42).
- **T6 pairs:** 20 dEchorate pairs, 7 of them also caught by the teacher filter. The 3 BUT pairs of T6 are not part of E1.
- A0 × S1 is empty again, as in the cross-validation. S8 keeps 11 + 8 pairs. A1 × S2 has 10 pairs, exactly at the limit, but no fold depends on it.

## Alignment: one deviation from the literal procedure

**The twin's direct peak is taken at the stored pair's sample, not at the loudest sample of the HT twin.** The plan expected the shifts to equal the stored ones because the positions are unchanged. With the unchanged script they don't:

- For 75 of 685 pairs the shift differs. In 54 pairs outside T6, a later reflection is now louder than the direct sound; 41 of them are A1 × S3. The direct sound is still at the stored sample, with 56–100 % of the twin's maximum.
- 18 pairs would fail the 2 ms check. Most of the others would pass it while being about 2 ms off, and 53 of the 54 also pass the teacher filter. They would train the student on misaligned pairs.
- So I anchored every pair at the stored sample. For pairs outside T6, stage 1 had checked that this sample is the direct sound. All shifts now equal the stored ones. Scaling is unchanged (direct peak of the twin = direct peak of the
  measurement, sign included), and `rir_dp` is cut ±2 ms around the same sample.

The list of differing pairs is in `stage3/shift_differences.csv`. Other checks: the measured peaks are the same in all 685 pairs, the labels of the S0–S7 pairs equal the stored ones, and the measured RIRs and positions of 30 random pairs equal the stored files.

## σ for L_emb and L_trunk

Locked model on 2000 HT-twin clips of the 468 kept pairs (all folds together; seed 7, SNR U[5, 20] dB, training speech and noise lists, as in the pilot).

| | median | min–max | ratio to the pilot's σ: median (min–max) |
|---|---|---|---|
| σ for L_emb (96 dimensions) | 0.269 | 0.036–0.805 | 1.00 (0.64–1.35) |
| σ for L_trunk (96 channels) | 0.090 | 0.054–0.311 | 0.96 (0.90–1.02) |

## What E1 is compared with

References on the held-out test RIRs, computed before any training (clip-level raw error; r = within-microphone r; 20 clips per RIR, SNR 20 dB, seed 42):

| unit | held out | twin r (ceiling) | twin raw (°) | zero-shot r | zero-shot raw (°) | constant raw (°) | counts for fidelity |
|---|---|---|---|---|---|---|---|
| f1-A0 | S0+S1 | -0.05 | 56.3 | +0.33 | 85.6 | 54.5 | no |
| f1-A1 | S0+S1 | +1.00 | 5.4 | +0.44 | 65.6 | 62.7 | yes |
| f2-A0 | S0+S2 | +0.93 | 11.0 | +0.80 | 61.8 | 37.7 | yes |
| f2-A1 | S0+S2 | +0.92 | 16.4 | +0.22 | 92.1 | 35.2 | yes |
| f3-A0 | S1+S2 | -0.99 | 56.1 | -0.63 | 99.9 | 55.3 | no |
| f3-A1 | S1+S2 | +0.97 | 17.9 | +0.32 | 57.8 | 74.5 | yes |
| f4-A0 | S3+S6 | +0.82 | 18.4 | +0.83 | 61.9 | 34.6 | yes |
| f4-A1 | S3+S6 | +0.73 | 17.6 | -0.49 | 81.6 | 44.8 | yes |
| f5-A0 | S3+S7 | +0.89 | 18.1 | -0.48 | 72.7 | 33.6 | yes |
| f5-A1 | S3+S7 | +0.98 | 7.7 | +0.36 | 61.4 | 42.1 | yes |
| f6-A0 | S6+S7 | +1.00 | 12.9 | +0.55 | 50.7 | 32.9 | yes |
| f6-A1 | S6+S7 | +0.87 | 20.0 | -0.35 | 61.3 | 36.4 | yes |

Synthetic guard of the locked model: 19.26° (first 1 000 clips of the cached synthetic test set), so the limit is 21.26°.

Some positions have no training pair and therefore no constant (f1-A1: 2 of 110 RIRs). There, model and constant are compared on the RIRs that have one.

For the review: E1 tests on ID RIRs only, with clamped metadata, while the cross-validation tested on all measured RIRs of the held-out sources with the original metadata. The hypothesis criterion compares the two as written, so this difference
is part of any gain.

Two readings for E1, fixed before any result: errors in the verdicts are clip-level means, as in the cross-validation's unit table; and the metadata swap leaves out held-out positions whose matching microphone on the other array has no ID RIR of the
fold's sources (3, 1 and 5 RIRs in folds 4, 5 and 6).

## Reproduce

`scripts/id_distill/stage3.py absmax pairs filter trees sigma`, `scripts/id_distill/e1.py refs`. Pairs: `/storage/reie/data/id-distill-pairs/dechorate-HT`. σ: `/storage/reie/experiments/id-distill/sigma_HT.pt`.
