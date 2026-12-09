# D-big / L-big: report

Written by the worker. Plan: `reports/distill-big/EXPERIMENTS_DISTILL_BIG.md`. Verdicts at step 7 500 with the criteria fixed in section 6; T3 (A0 × held-out S3, S7) is the main test, T1 (A1 × S3, S7) and T2 (A0 × training sources S0, S1, S2, S6) are secondary. S8 is in no test set.

**D-big, T3 (main): FAIL.** 1. not met: order acc 0.76 (≥ 0.75), within-mic r +0.41 (≥ 0.50); 2. not met: raw 36.5° (< global constant 29.7°), edge 0.00 (≤ 0.25); 3. met: arrays swapped 53.2° − 36.5° = +16.7° (≥ 10°); 4. met: synthetic guard 18.59° vs locked 19.26° (≤ +2°); 5. not met: within-mic r +0.41 vs L-big +0.70 (≥ +0.2)

**D-big, T1 (secondary): PARTIAL.** 1. not met: order acc 0.62 (≥ 0.74), within-mic r +0.46 (≥ 0.40); 2. met: raw 39.5° (< training-source constant 55.7°), edge 0.00 (≤ 0.25); 3. not met: arrays swapped 45.9° − 39.5° = +6.4° (≥ 10°); 4. met: synthetic guard 18.59° vs locked 19.26° (≤ +2°); 5. met: within-mic r +0.46 vs L-big -0.78 (≥ +0.2)

**D-big, T2 (secondary): PARTIAL.** 1. met: order acc 0.85 (≥ 0.46), within-mic r +0.72 (≥ 0.21); 2. not met: raw 40.2° (< global constant 35.1°), edge 0.00 (≤ 0.25); 3. met: arrays swapped 88.0° − 40.2° = +47.7° (≥ 10°); 4. met: synthetic guard 18.59° vs locked 19.26° (≤ +2°); 5. not met: within-mic r +0.72 vs L-big +0.81 (≥ +0.2)

**L-big, T3 (main): PASS.** 1. met: order acc 0.98 (≥ 0.75), within-mic r +0.70 (≥ 0.50); 2. met: raw 21.7° (< global constant 29.7°), edge 0.02 (≤ 0.25); 3. met: arrays swapped 33.9° − 21.7° = +12.2° (≥ 10°); 4. met: synthetic guard 18.51° vs locked 19.26° (≤ +2°)

**L-big, T1 (secondary): PARTIAL.** 1. not met: order acc 0.00 (≥ 0.74), within-mic r -0.78 (≥ 0.40); 2. met: raw 50.5° (< training-source constant 55.7°), edge 0.00 (≤ 0.25); 3. not met: arrays swapped 31.9° − 50.5° = -18.7° (≥ 10°); 4. met: synthetic guard 18.51° vs locked 19.26° (≤ +2°)

**L-big, T2 (secondary): PARTIAL.** 1. met: order acc 0.88 (≥ 0.46), within-mic r +0.81 (≥ 0.21); 2. not met: raw 36.2° (< global constant 35.1°), edge 0.17 (≤ 0.25); 3. met: arrays swapped 69.2° − 36.2° = +33.0° (≥ 10°); 4. met: synthetic guard 18.51° vs locked 19.26° (≤ +2°)

## Comparison at the judged step

D-big and L-big at step 7 500; the pilot's D and L at step 20 000, re-scored per test set from their prediction CSVs (the pilot trained on A0 and A1 × S0, S1, S2, S6, so T2 was a training set for the pilot, not a test). Locked = step 0; teacher = locked model on the twin (pre-flight ceiling).

**T3** (A0 × S3, S7; 110 RIRs). Thresholds: order ≥ 0.75, r ≥ 0.50. References: global constant 29.7° raw, oracle constant per position 10.2° (oracle, not a gate).

| model | raw ° | folded ° | dist m | edge | order acc | within-mic r | raw arrays swapped ° |
|---|---|---|---|---|---|---|---|
| locked (step 0) | 74.7 | 64.4 | 1.15 | 0.63 | 0.22 | -0.58 | 74.4 |
| teacher on twin (ceiling) | 22.7 | 21.4 | 0.30 | 0.00 | 0.98 | 0.86 | – |
| D-big 7 500 | 36.5 | 31.5 | 0.57 | 0.00 | 0.76 | 0.41 | 53.2 |
| L-big 7 500 | 21.7 | 18.6 | 0.44 | 0.02 | 0.98 | 0.70 | 33.9 |
| pilot D 20 000 | 24.7 | 22.7 | 0.59 | 0.00 | 0.95 | 0.73 | 49.4 |
| pilot L 20 000 | 35.8 | 24.3 | 0.58 | 0.00 | 0.31 | -0.40 | 29.1 |

**T1** (A1 × S3, S7; 110 RIRs). Thresholds: order ≥ 0.74, r ≥ 0.40. References: global constant 58.0° raw, training-source constant 55.7°, oracle constant per position 12.8° (oracle, not a gate).

| model | raw ° | folded ° | dist m | edge | order acc | within-mic r | raw arrays swapped ° |
|---|---|---|---|---|---|---|---|
| locked (step 0) | 61.4 | 45.7 | 1.37 | 0.60 | 0.44 | 0.16 | 84.6 |
| teacher on twin (ceiling) | 18.7 | 14.8 | 0.37 | 0.01 | 0.93 | 0.54 | – |
| D-big 7 500 | 39.5 | 21.8 | 0.65 | 0.00 | 0.62 | 0.46 | 45.9 |
| L-big 7 500 | 50.5 | 21.8 | 0.59 | 0.00 | 0.00 | -0.78 | 31.9 |
| pilot D 20 000 | 29.0 | 21.2 | 0.58 | 0.00 | 0.47 | 0.05 | 52.5 |
| pilot L 20 000 | 19.0 | 14.1 | 0.48 | 0.00 | 0.85 | 0.55 | 65.8 |

**T2** (A0 × S0, S1, S2, S6; 220 RIRs). Thresholds: order ≥ 0.46, r ≥ 0.21. References: global constant 35.1° raw, oracle constant per position 32.3° (oracle, not a gate).

| model | raw ° | folded ° | dist m | edge | order acc | within-mic r | raw arrays swapped ° |
|---|---|---|---|---|---|---|---|
| locked (step 0) | 69.8 | 34.3 | 0.84 | 0.68 | 0.49 | 0.35 | 87.8 |
| teacher on twin (ceiling) | 44.4 | 22.6 | 0.33 | 0.01 | 0.57 | 0.28 | – |
| D-big 7 500 | 40.2 | 18.3 | 0.63 | 0.00 | 0.85 | 0.72 | 88.0 |
| L-big 7 500 | 36.2 | 18.4 | 0.54 | 0.17 | 0.88 | 0.81 | 69.2 |
| pilot D 20 000 | 45.5 | 23.8 | 0.30 | 0.01 | 0.54 | 0.24 | – |
| pilot L 20 000 | 2.2 | 2.1 | 0.08 | 0.07 | 1.00 | 1.00 | – |

## D-big over checkpoints

**T3**

| step | raw | raw RIR-med | folded | dist m | edge | r(angle) | r(dist) | order acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | student on twin raw | student on twin order | gap KL | gap emb | gap trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 74.7 | 73.5 | 64.4 | 1.15 | 0.63 | -0.45 | -0.50 | 0.22 | -0.58 | -0.39 | 74.4 | 22.7 | 0.98 | 7.90 | 1.77 | 0.393 |
| 2500 | 41.9 | 38.9 | 35.5 | 0.62 | 0.01 | 0.25 | 0.48 | 0.62 | 0.38 | 0.18 | 55.7 | 25.4 | 0.98 | 2.55 | 0.57 | 0.334 |
| 5000 | 35.1 | 28.9 | 30.6 | 0.58 | 0.00 | 0.34 | 0.60 | 0.80 | 0.49 | 0.24 | 52.7 | 15.5 | 0.98 | 2.33 | 0.54 | 0.328 |
| 7500 | 36.5 | 30.5 | 31.5 | 0.57 | 0.00 | 0.28 | 0.64 | 0.76 | 0.41 | 0.21 | 53.2 | 16.3 | 0.98 | 2.33 | 0.54 | 0.327 |

**T1**

| step | raw | raw RIR-med | folded | dist m | edge | r(angle) | r(dist) | order acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | student on twin raw | student on twin order | gap KL | gap emb | gap trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 61.4 | 58.4 | 45.7 | 1.37 | 0.60 | 0.13 | -0.87 | 0.44 | 0.16 | 0.19 | 84.6 | 18.7 | 0.93 | 7.63 | 1.84 | 0.403 |
| 2500 | 35.9 | 31.4 | 24.7 | 0.66 | 0.00 | 0.31 | -0.43 | 0.55 | 0.42 | 0.21 | 61.0 | 24.4 | 0.85 | 2.89 | 0.64 | 0.342 |
| 5000 | 39.5 | 33.9 | 21.6 | 0.66 | 0.00 | 0.26 | -0.40 | 0.56 | 0.37 | 0.19 | 45.7 | 20.1 | 0.95 | 2.75 | 0.60 | 0.336 |
| 7500 | 39.5 | 34.9 | 21.8 | 0.65 | 0.00 | 0.31 | -0.43 | 0.62 | 0.46 | 0.22 | 45.9 | 21.2 | 0.95 | 2.75 | 0.61 | 0.335 |

**T2**

| step | raw | raw RIR-med | folded | dist m | edge | r(angle) | r(dist) | order acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | student on twin raw | student on twin order | gap KL | gap emb | gap trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 69.8 | 67.1 | 34.3 | 0.84 | 0.68 | 0.30 | 0.76 | 0.49 | 0.35 | 0.31 | 87.8 | 44.4 | 0.57 | 5.77 | 1.68 | 0.368 |
| 2500 | 35.4 | 32.9 | 19.1 | 0.66 | 0.04 | 0.70 | 0.91 | 0.82 | 0.73 | 0.68 | 96.1 | 44.8 | 0.52 | 2.68 | 0.63 | 0.321 |
| 5000 | 40.4 | 37.4 | 18.3 | 0.63 | 0.00 | 0.66 | 0.93 | 0.84 | 0.72 | 0.62 | 87.5 | 47.6 | 0.51 | 2.48 | 0.57 | 0.316 |
| 7500 | 40.2 | 37.7 | 18.3 | 0.63 | 0.00 | 0.67 | 0.93 | 0.85 | 0.72 | 0.63 | 88.0 | 48.2 | 0.52 | 2.52 | 0.58 | 0.315 |

Memorisation (measured training pairs, raw °) and synthetic guard:

| step | G1 (arr01 A1) | G2 (arrays 2–5) | G3 (BUT) | synth 1000 ° | synth 5000 ° |
|---|---|---|---|---|---|
| 0 | 67.8 | 75.5 | 45.8 | 19.26 | 19.56 |
| 2500 | 15.8 | 80.0 | 44.3 | 19.35 | – |
| 5000 | 10.8 | 77.3 | 44.6 | 18.14 | – |
| 7500 | 10.5 | 76.2 | 44.7 | 18.59 | 18.58 |

## L-big over checkpoints

**T3**

| step | raw | raw RIR-med | folded | dist m | edge | r(angle) | r(dist) | order acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | student on twin raw | student on twin order | gap KL | gap emb | gap trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 74.7 | 73.5 | 64.4 | 1.15 | 0.63 | -0.45 | -0.50 | 0.22 | -0.58 | -0.39 | 74.4 | 22.7 | 0.98 | 7.90 | 1.77 | 0.393 |
| 2500 | 25.4 | 19.3 | 21.8 | 0.52 | 0.01 | 0.48 | 0.80 | 0.95 | 0.63 | 0.40 | 38.9 | 15.8 | 0.98 | 2.60 | 2.09 | 0.539 |
| 5000 | 22.7 | 18.6 | 19.9 | 0.43 | 0.02 | 0.53 | 0.88 | 0.98 | 0.71 | 0.47 | 36.4 | 13.9 | 0.98 | 2.33 | 3.16 | 0.578 |
| 7500 | 21.7 | 17.9 | 18.6 | 0.44 | 0.02 | 0.51 | 0.88 | 0.98 | 0.70 | 0.43 | 33.9 | 14.4 | 0.98 | 2.61 | 3.46 | 0.591 |

**T1**

| step | raw | raw RIR-med | folded | dist m | edge | r(angle) | r(dist) | order acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | student on twin raw | student on twin order | gap KL | gap emb | gap trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 61.4 | 58.4 | 45.7 | 1.37 | 0.60 | 0.13 | -0.87 | 0.44 | 0.16 | 0.19 | 84.6 | 18.7 | 0.93 | 7.63 | 1.84 | 0.403 |
| 2500 | 45.2 | 45.3 | 22.5 | 0.58 | 0.00 | -0.75 | -0.16 | 0.02 | -0.85 | -0.64 | 38.0 | 16.5 | 0.93 | 3.30 | 1.89 | 0.581 |
| 5000 | 49.5 | 48.7 | 21.4 | 0.61 | 0.00 | -0.78 | 0.19 | 0.00 | -0.86 | -0.67 | 33.0 | 12.0 | 0.97 | 4.37 | 2.75 | 0.638 |
| 7500 | 50.5 | 50.7 | 21.8 | 0.59 | 0.00 | -0.67 | 0.26 | 0.00 | -0.78 | -0.61 | 31.9 | 14.1 | 0.97 | 4.39 | 2.96 | 0.652 |

**T2**

| step | raw | raw RIR-med | folded | dist m | edge | r(angle) | r(dist) | order acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | student on twin raw | student on twin order | gap KL | gap emb | gap trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 69.8 | 67.1 | 34.3 | 0.84 | 0.68 | 0.30 | 0.76 | 0.49 | 0.35 | 0.31 | 87.8 | 44.4 | 0.57 | 5.77 | 1.68 | 0.368 |
| 2500 | 34.2 | 33.8 | 19.4 | 0.51 | 0.12 | 0.82 | 0.95 | 0.89 | 0.84 | 0.78 | 72.8 | 44.0 | 0.56 | 3.65 | 2.32 | 0.532 |
| 5000 | 35.2 | 34.3 | 18.3 | 0.56 | 0.11 | 0.83 | 0.96 | 0.92 | 0.84 | 0.79 | 71.5 | 44.6 | 0.49 | 4.69 | 3.48 | 0.575 |
| 7500 | 36.2 | 36.5 | 18.4 | 0.54 | 0.17 | 0.78 | 0.96 | 0.88 | 0.81 | 0.78 | 69.2 | 46.2 | 0.47 | 4.74 | 3.70 | 0.587 |

Memorisation (measured training pairs, raw °) and synthetic guard:

| step | G1 (arr01 A1) | G2 (arrays 2–5) | G3 (BUT) | synth 1000 ° | synth 5000 ° |
|---|---|---|---|---|---|
| 0 | 67.8 | 75.5 | 45.8 | 19.26 | 19.56 |
| 2500 | 5.9 | 13.4 | 35.3 | 19.09 | – |
| 5000 | 4.6 | 10.0 | 33.0 | 18.28 | – |
| 7500 | 3.9 | 8.5 | 31.3 | 18.51 | 18.66 |

## Per source at step 7 500 (raw ° / edge)

**T3**

| model | S3 | S7 |
|---|---|---|
| locked (step 0) | 80.2 / 0.69 | 69.1 / 0.56 |
| D-big | 43.8 / 0.00 | 29.2 / 0.00 |
| L-big | 23.8 / 0.04 | 19.5 / 0.00 |

**T1**

| model | S3 | S7 |
|---|---|---|
| locked (step 0) | 78.8 / 0.80 | 44.0 / 0.40 |
| D-big | 48.4 / 0.00 | 30.7 / 0.00 |
| L-big | 31.4 / 0.00 | 69.7 / 0.00 |

**T2**

| model | S0 | S1 | S2 | S6 |
|---|---|---|---|---|
| locked (step 0) | 52.0 / 0.62 | 112.1 / 0.89 | 74.1 / 0.71 | 40.9 / 0.51 |
| D-big | 19.2 / 0.00 | 37.7 / 0.02 | 51.6 / 0.00 | 52.5 / 0.00 |
| L-big | 16.8 / 0.00 | 23.3 / 0.67 | 44.0 / 0.00 | 60.7 / 0.00 |

## Pre-flight (details: PREFLIGHT.md)

| test | teacher order acc | teacher within-mic r | threshold order | threshold r |
|---|---|---|---|---|
| T3 | 0.976 | 0.86 | 0.75 | 0.50 |
| T1 | 0.925 | 0.54 | 0.74 | 0.40 |
| T2 | 0.573 | 0.28 | 0.46 | 0.21 |

Training pairs after filters: G1 152, G2 522, G3 373 (G1 teacher-error filter dropped 61, 50 of them S2). σ_d median 0.358, σ_c median 0.157.

## Loss curves (every term)

![loss_synthetic.png](loss_synthetic.png)
![loss_real_D.png](loss_real_D.png)
![loss_real_L.png](loss_real_L.png)

## Commands and code

- Code: branch `twin-adapt`; report generated at `27ebf9e` by `scripts/distill/big_report.py`.
- Data: `python scripts/distill/big_data.py candidates`, `... big_data.py filter`; pre-flight `scripts/distill/big_preflight.py`.
- Launch: `bash scripts/distill/run_big.sh` (D-big GPU 0, L-big GPU 1, one `big_eval.py watch` per arm). Training: `train_distill.py --arm D|L --pairs /storage/reie/experiments/distill-big/pairs_train.csv --balance group --steps 7500 --ckpt-every 2500 [--kl-groups G1 --sigma /storage/reie/experiments/distill-big/sigma.pt]`.
- Step 0: `python scripts/distill/big_eval.py one --arm L --ckpt <locked best.tar> --out /storage/reie/experiments/distill-big/step0 --full`.
- Per-RIR prediction CSVs: `/storage/reie/experiments/distill-big/{step0,D,L}/…/per_entry_preds.csv`.
- W&B: project `rec-rir-localization`, group `distill-big`, runs `distill-big-D`, `distill-big-L` (mirrored by `scripts/distill/wandb_sync.py`).
