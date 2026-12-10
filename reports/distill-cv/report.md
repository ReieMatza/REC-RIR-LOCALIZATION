# Distill-CV: distillation vs labels vs both, six folds of held-out source pairs

Written by the worker. Plan: `reports/distill-cv/EXPERIMENTS_DISTILL_CV.md`. Judged at step 5 000. Unit = one fold × one array (A0, A1): 12 units. Criteria fixed in advance (section 5).

## Verdicts (all 12 units)

- **D: does not generalize** (all units): unit-correct in 8 of 12 (needs ≥ 9), mean within-microphone r +0.36 (needs ≥ 0.40); mean raw 36.4° against the training-source constant 46.1°.
- **L: does not generalize** (all units): unit-correct in 9 of 12 (needs ≥ 9), mean within-microphone r +0.36 (needs ≥ 0.40); mean raw 31.3° against the training-source constant 46.1°.
- **DL: does not generalize** (all units): unit-correct in 8 of 12 (needs ≥ 9), mean within-microphone r +0.31 (needs ≥ 0.40); mean raw 35.3° against the training-source constant 46.1°.
- **D vs L: neither better** — D's r higher in 5 of 12 units, lower in 7; mean difference +0.001 (needs ≥ 9 units and ≥ 0.20); sign test p = 0.77 (descriptive).
- **DL vs L: neither better** — DL's r higher in 5 of 12 units, lower in 7; mean difference -0.048 (needs ≥ 9 units and ≥ 0.20); sign test p = 0.77 (descriptive).
- **DL vs D: neither better** — DL's r higher in 5 of 12 units, lower in 7; mean difference -0.049 (needs ≥ 9 units and ≥ 0.20); sign test p = 0.77 (descriptive).

## Secondary: teacher-reliable units only

Units where the teacher (locked model on the twin) orders the held-out pair correctly: 11 of 12 (not: f3-A0).

- **D: does not generalize** (teacher-reliable units): unit-correct in 7 of 11 (needs ≥ 9), mean within-microphone r +0.33 (needs ≥ 0.40); mean raw 37.2° against the training-source constant 45.2°.
- **L: does not generalize** (teacher-reliable units): unit-correct in 8 of 11 (needs ≥ 9), mean within-microphone r +0.31 (needs ≥ 0.40); mean raw 32.7° against the training-source constant 45.2°.
- **DL: does not generalize** (teacher-reliable units): unit-correct in 7 of 11 (needs ≥ 9), mean within-microphone r +0.28 (needs ≥ 0.40); mean raw 36.4° against the training-source constant 45.2°.
- **D vs L: neither better** — D's r higher in 5 of 11 units, lower in 6; mean difference +0.019 (needs ≥ 9 units and ≥ 0.20); sign test p = 1.00 (descriptive).
- **DL vs L: neither better** — DL's r higher in 5 of 11 units, lower in 6; mean difference -0.035 (needs ≥ 9 units and ≥ 0.20); sign test p = 1.00 (descriptive).
- **DL vs D: neither better** — DL's r higher in 4 of 11 units, lower in 7; mean difference -0.054 (needs ≥ 9 units and ≥ 0.20); sign test p = 0.55 (descriptive).

## Summary over the 12 units (step 5 000)

| model | units correct | mean within-mic r | median within-mic r | mean raw ° | mean memorisation raw ° | mean synthetic guard ° |
|---|---|---|---|---|---|---|
| locked (step 0) | 5 / 12 | 0.15 | 0.33 | 69.6 | – | – |
| teacher on twin (ceiling) | 11 / 12 | 0.67 | 0.87 | – | – | – |
| D | 8 / 12 | 0.36 | 0.57 | 36.4 | 18.9 | 19.43 |
| L | 9 / 12 | 0.36 | 0.81 | 31.3 | 8.1 | 18.61 |
| DL | 8 / 12 | 0.31 | 0.62 | 35.3 | 12.8 | 19.26 |
| training-source constant | – | – | – | 46.1 | – | – |

Synthetic guard of the locked model on the same 1000 clips: 19.26°.

## Folds and training pairs

All 15 source pairs differ by ≥ 10° on both arrays (median over positions); the first lexicographic choice of 6 pairs with every source held out exactly twice:

| fold | held out | training sources | aligned candidates (A0+A1) | kept after teacher filter | dropped by source_array |
|---|---|---|---|---|---|
| f1 | S0+S1 | S2, S3, S6, S7 | 392 | 246 | S2_A0 13, S2_A1 51, S3_A0 28, S3_A1 5, S6_A0 12, S6_A1 7, S7_A0 11, S7_A1 19 |
| f2 | S0+S2 | S1, S3, S6, S7 | 395 | 262 | S1_A0 50, S1_A1 1, S3_A0 28, S3_A1 5, S6_A0 12, S6_A1 7, S7_A0 11, S7_A1 19 |
| f3 | S1+S2 | S0, S3, S6, S7 | 400 | 294 | S0_A0 20, S0_A1 4, S3_A0 28, S3_A1 5, S6_A0 12, S6_A1 7, S7_A0 11, S7_A1 19 |
| f4 | S3+S6 | S0, S1, S2, S7 | 409 | 240 | S0_A0 20, S0_A1 4, S1_A0 50, S1_A1 1, S2_A0 13, S2_A1 51, S7_A0 11, S7_A1 19 |
| f5 | S3+S7 | S0, S1, S2, S6 | 416 | 258 | S0_A0 20, S0_A1 4, S1_A0 50, S1_A1 1, S2_A0 13, S2_A1 51, S6_A0 12, S6_A1 7 |
| f6 | S6+S7 | S0, S1, S2, S3 | 416 | 244 | S0_A0 20, S0_A1 4, S1_A0 50, S1_A1 1, S2_A0 13, S2_A1 51, S3_A0 28, S3_A1 5 |

## Arm D: per unit

| unit | held out | correct | order acc | within-mic r | raw ° | raw RIR-med ° | folded ° | dist m | edge | raw arrays swapped ° | training-source constant ° | memorisation raw ° | within-mic r at 2 500 | synth guard ° |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f1-A0 | S0+S1 | yes | 1.00 | 0.88 | 33.6 | 28.7 | 21.0 | 0.58 | 0.10 | 97.3 | 55.0 | 18.2 | 0.86 | 18.61 |
| f1-A1 | S0+S1 | yes | 1.00 | 0.95 | 28.2 | 19.4 | 18.0 | 0.45 | 0.10 | 99.6 | 62.0 | 23.8 | 0.92 | 18.61 |
| f2-A0 | S0+S2 | yes | 1.00 | 0.86 | 30.2 | 29.7 | 18.3 | 0.39 | 0.01 | 71.0 | 33.4 | 33.5 | 0.87 | 19.11 |
| f2-A1 | S0+S2 | no | 0.29 | -0.51 | 62.1 | 62.6 | 35.4 | 0.41 | 0.02 | 38.5 | 48.8 | 12.5 | -0.30 | 19.11 |
| f3-A0 | S1+S2 | yes | 0.78 | 0.61 | 27.4 | 25.1 | 18.1 | 0.42 | 0.13 | 111.3 | 56.5 | 20.4 | 0.68 | 19.69 |
| f3-A1 | S1+S2 | yes | 1.00 | 0.95 | 38.8 | 34.3 | 34.1 | 0.28 | 0.00 | 83.8 | 64.4 | 14.8 | 0.92 | 19.69 |
| f4-A0 | S3+S6 | yes | 0.67 | 0.54 | 30.1 | 27.4 | 28.7 | 0.37 | 0.02 | 74.3 | 36.9 | 14.4 | 0.60 | 19.44 |
| f4-A1 | S3+S6 | no | 0.24 | -0.52 | 52.5 | 56.9 | 33.4 | 0.51 | 0.00 | 58.6 | 38.2 | 19.3 | -0.02 | 19.44 |
| f5-A0 | S3+S7 | yes | 0.98 | 0.84 | 30.3 | 24.6 | 26.9 | 0.53 | 0.01 | 49.7 | 31.6 | 15.1 | 0.71 | 19.94 |
| f5-A1 | S3+S7 | yes | 0.56 | 0.08 | 24.2 | 21.3 | 19.9 | 0.54 | 0.00 | 69.2 | 55.4 | 20.4 | 0.16 | 19.94 |
| f6-A0 | S6+S7 | no | 0.22 | -0.36 | 38.8 | 39.9 | 25.3 | 0.76 | 0.00 | 61.2 | 34.2 | 17.3 | -0.15 | 19.79 |
| f6-A1 | S6+S7 | no | 0.24 | -0.04 | 40.2 | 39.5 | 19.5 | 0.98 | 0.00 | 61.6 | 37.2 | 17.7 | -0.06 | 19.79 |

## Arm L: per unit

| unit | held out | correct | order acc | within-mic r | raw ° | raw RIR-med ° | folded ° | dist m | edge | raw arrays swapped ° | training-source constant ° | memorisation raw ° | within-mic r at 2 500 | synth guard ° |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f1-A0 | S0+S1 | yes | 1.00 | 0.86 | 42.0 | 41.2 | 36.8 | 0.64 | 0.03 | 81.6 | 55.0 | 3.4 | 0.87 | 18.32 |
| f1-A1 | S0+S1 | yes | 0.96 | 0.87 | 43.4 | 40.1 | 36.0 | 0.58 | 0.05 | 88.3 | 62.0 | 6.9 | 0.94 | 18.32 |
| f2-A0 | S0+S2 | yes | 1.00 | 0.97 | 18.5 | 17.6 | 16.0 | 0.36 | 0.00 | 65.3 | 33.4 | 21.1 | 0.98 | 18.58 |
| f2-A1 | S0+S2 | yes | 0.55 | -0.36 | 43.6 | 43.8 | 27.7 | 0.44 | 0.00 | 47.7 | 48.8 | 3.8 | -0.32 | 18.58 |
| f3-A0 | S1+S2 | yes | 0.96 | 0.81 | 15.5 | 11.9 | 13.2 | 0.27 | 0.07 | 97.8 | 56.5 | 4.0 | 0.80 | 18.49 |
| f3-A1 | S1+S2 | yes | 0.98 | 0.97 | 29.7 | 26.3 | 24.5 | 0.24 | 0.00 | 63.4 | 64.4 | 4.4 | 0.95 | 18.49 |
| f4-A0 | S3+S6 | yes | 0.96 | 0.81 | 15.5 | 13.0 | 14.9 | 0.42 | 0.00 | 54.7 | 36.9 | 11.3 | 0.82 | 18.76 |
| f4-A1 | S3+S6 | no | 0.02 | -0.85 | 37.4 | 37.9 | 16.8 | 0.42 | 0.00 | 39.6 | 38.2 | 7.7 | -0.84 | 18.76 |
| f5-A0 | S3+S7 | yes | 0.96 | 0.95 | 27.2 | 21.3 | 24.1 | 0.52 | 0.00 | 38.4 | 31.6 | 9.9 | 0.94 | 18.58 |
| f5-A1 | S3+S7 | no | 0.40 | -0.43 | 24.4 | 22.8 | 14.3 | 0.48 | 0.00 | 61.0 | 55.4 | 9.7 | -0.42 | 18.58 |
| f6-A0 | S6+S7 | no | 0.07 | -0.73 | 43.5 | 44.4 | 26.9 | 0.63 | 0.00 | 51.5 | 34.2 | 7.3 | -0.76 | 18.93 |
| f6-A1 | S6+S7 | yes | 0.58 | 0.41 | 35.0 | 33.8 | 15.0 | 0.72 | 0.00 | 51.2 | 37.2 | 7.5 | 0.37 | 18.93 |

## Arm DL: per unit

| unit | held out | correct | order acc | within-mic r | raw ° | raw RIR-med ° | folded ° | dist m | edge | raw arrays swapped ° | training-source constant ° | memorisation raw ° | within-mic r at 2 500 | synth guard ° |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f1-A0 | S0+S1 | yes | 1.00 | 0.86 | 35.3 | 32.7 | 24.9 | 0.61 | 0.07 | 91.2 | 55.0 | 11.7 | 0.85 | 18.89 |
| f1-A1 | S0+S1 | yes | 1.00 | 0.92 | 29.3 | 24.1 | 21.0 | 0.55 | 0.05 | 93.4 | 62.0 | 14.5 | 0.92 | 18.89 |
| f2-A0 | S0+S2 | yes | 1.00 | 0.92 | 24.6 | 23.1 | 16.0 | 0.38 | 0.00 | 66.9 | 33.4 | 27.1 | 0.93 | 18.78 |
| f2-A1 | S0+S2 | no | 0.33 | -0.37 | 54.4 | 53.2 | 30.3 | 0.38 | 0.00 | 39.5 | 48.8 | 7.7 | -0.24 | 18.78 |
| f3-A0 | S1+S2 | yes | 0.87 | 0.61 | 22.1 | 19.9 | 16.8 | 0.40 | 0.04 | 109.3 | 56.5 | 12.1 | 0.69 | 19.95 |
| f3-A1 | S1+S2 | yes | 0.95 | 0.92 | 40.4 | 37.1 | 31.3 | 0.26 | 0.00 | 77.2 | 64.4 | 8.2 | 0.93 | 19.95 |
| f4-A0 | S3+S6 | yes | 0.89 | 0.63 | 23.1 | 20.7 | 22.6 | 0.32 | 0.00 | 70.0 | 36.9 | 9.4 | 0.60 | 18.83 |
| f4-A1 | S3+S6 | no | 0.11 | -0.75 | 49.3 | 51.0 | 29.2 | 0.47 | 0.00 | 54.3 | 38.2 | 15.0 | -0.74 | 18.83 |
| f5-A0 | S3+S7 | yes | 0.75 | 0.66 | 38.1 | 36.8 | 31.4 | 0.50 | 0.00 | 49.4 | 31.6 | 7.7 | 0.37 | 19.76 |
| f5-A1 | S3+S7 | yes | 0.55 | -0.26 | 27.8 | 24.2 | 19.7 | 0.53 | 0.00 | 74.7 | 55.4 | 15.9 | 0.00 | 19.76 |
| f6-A0 | S6+S7 | no | 0.15 | -0.60 | 40.3 | 42.7 | 25.7 | 0.62 | 0.00 | 58.7 | 34.2 | 11.7 | -0.54 | 19.32 |
| f6-A1 | S6+S7 | no | 0.27 | 0.14 | 38.3 | 37.3 | 17.4 | 0.85 | 0.00 | 57.2 | 37.2 | 12.7 | 0.16 | 19.32 |

## References per unit

| unit | locked correct | locked order | locked r | locked raw ° | locked edge | teacher correct | teacher order | teacher r | teacher raw ° |
|---|---|---|---|---|---|---|---|---|---|
| f1-A0 | no | 0.35 | 0.37 | 82.0 | 0.75 | yes | 0.92 | 0.69 | 62.7 |
| f1-A1 | yes | 0.53 | 0.53 | 61.0 | 0.82 | yes | 0.93 | 0.93 | 11.9 |
| f2-A0 | yes | 0.89 | 0.78 | 63.0 | 0.66 | yes | 0.88 | 0.88 | 22.6 |
| f2-A1 | no | 0.40 | 0.29 | 86.1 | 0.85 | yes | 0.91 | 0.65 | 26.5 |
| f3-A0 | no | 0.18 | -0.55 | 93.1 | 0.80 | no | 0.02 | -0.95 | 62.4 |
| f3-A1 | no | 0.45 | 0.37 | 59.0 | 0.80 | yes | 0.98 | 0.93 | 21.4 |
| f4-A0 | yes | 0.87 | 0.80 | 60.6 | 0.60 | yes | 0.91 | 0.66 | 26.4 |
| f4-A1 | yes | 0.55 | -0.45 | 78.3 | 0.73 | yes | 0.98 | 0.93 | 16.3 |
| f5-A0 | no | 0.22 | -0.58 | 74.7 | 0.63 | yes | 0.98 | 0.85 | 22.8 |
| f5-A1 | no | 0.44 | 0.16 | 61.4 | 0.60 | yes | 0.93 | 0.53 | 18.9 |
| f6-A0 | yes | 0.78 | 0.53 | 55.0 | 0.54 | yes | 0.97 | 0.92 | 22.8 |
| f6-A1 | no | 0.40 | -0.46 | 60.9 | 0.53 | yes | 0.96 | 0.95 | 19.2 |

## Per held-out source (step 5 000, raw ° per arm; both arrays)

| fold | source | D | L | DL | locked |
|---|---|---|---|---|---|
| f1 | S0 | 27.0 | 36.2 | 25.9 | 70.0 |
| f1 | S1 | 34.8 | 49.1 | 38.7 | 73.0 |
| f2 | S0 | 48.6 | 44.3 | 45.1 | 70.0 |
| f2 | S2 | 43.6 | 17.7 | 33.9 | 79.1 |
| f3 | S1 | 17.2 | 20.5 | 18.9 | 73.0 |
| f3 | S2 | 49.0 | 24.6 | 43.6 | 79.1 |
| f4 | S3 | 37.9 | 18.5 | 30.7 | 79.5 |
| f4 | S6 | 44.8 | 34.4 | 41.7 | 59.4 |
| f5 | S3 | 34.4 | 21.2 | 35.0 | 79.5 |
| f5 | S7 | 20.1 | 30.5 | 30.9 | 56.6 |
| f6 | S6 | 37.2 | 32.3 | 35.5 | 59.4 |
| f6 | S7 | 41.9 | 46.2 | 43.2 | 56.6 |

## Commands and code

- Code: branch `twin-adapt`; report generated at `1a3d901` by `scripts/distill/cv_report.py`.
- Data: `python scripts/distill/cv_data.py folds`, `... trees`, `... filter` (teacher predictions: the locked model on `/storage/reie/data/distill-cv-eval/twin_all`, 607 aligned pairs × 20 clips).
- References: `python scripts/distill/cv_eval.py step0` (locked-model predictions reused from the D-big step-0 run, same protocol).
- Runs: `python scripts/distill/cv_queue.py --gpu 0` and `--gpu 1` (D and L folds 1–6, then DL); each run `train_distill.py --arm D|L|DL --pairs <EXP>/f<k>/pairs_train.csv --heldout Sa Sb --steps 5000 --ckpt-every 2500`; evaluation `cv_eval.evaluate` at 2 500 and 5 000.
- Per-RIR predictions: `/storage/reie/experiments/distill-cv/f<k>/<arm>/evals/step<N>/{heldout_normal,heldout_arrayswap,train_normal}/per_entry_preds.csv`.
- W&B: project `rec-rir-localization`, group `distill-cv`, runs `cv-f<k>-<arm>` and `cv-summary` (unit tables).
