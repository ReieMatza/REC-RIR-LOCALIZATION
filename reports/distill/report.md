# Distillation pilot: report

Written by the worker. Plan: `reports/distill/EXPERIMENTS_DISTILL.md` (amended) and `ANSWERS.md` (sections 1–9). Verdicts are applied to the step-20 000 checkpoint, as fixed in advance. D-film was cancelled by the author/planner (EXPERIMENTS_DISTILL_BIG.md section 0) at about step 2 150 of training, before its first checkpoint; it has no results.

**Arm D: PARTIAL.** 1. not met: sign acc 0.71 (≥ 0.75), within-mic r 0.36 (≥ 0.5); 2. met: raw 26.9° (< 45.77°), edge 0.00 (≤ 0.25); 3. met: arrays swapped 51.0° − 26.9° = 24.1° (≥ 10°); 4. met: synthetic guard 18.33° vs locked 19.26° (≤ +2°); 5. not met: raw 26.9° vs L 27.4° (≥ 5° lower)

**Arm L: PARTIAL.** 1. not met: sign acc 0.58 (≥ 0.75), within-mic r -0.01 (≥ 0.5); 2. met: raw 27.4° (< 45.77°), edge 0.00 (≤ 0.25); 3. met: arrays swapped 47.4° − 27.4° = 20.0° (≥ 10°); 4. met: synthetic guard 17.91° vs locked 19.26° (≤ +2°)

**Arm D-film: cancelled (not run to a checkpoint).**

## Setup

- Teacher and start: locked `best.tar` (epoch 40), config `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`.
- Training pairs: A0/A1 sources S0, S1, S2, S6 that passed the 2 ms check: **416** (S0 110, S1 105, S2 102, S6 99). Held-out S3 + S7: **191** aligned pairs; evaluation 1 uses all **220** measured RIRs (and the 191 as a subset). S8 excluded.
- 20 000 optimizer steps, effective batch 4 (2 synthetic + 2 real; per-GPU 2 × 2-step accumulation), AdamW lr 1e-4 cosine to 1e-6, seed 2024, fp16 autocast + GradScaler, clipping as the locked trainer (on the scaled gradients). Heads (angle_fc*, radius_head and their FiLM) frozen; all FiLM frozen; `embedding_1dconv.bn1` in eval mode. D: L_KL (τ = 2) + L_emb + L_trunk vs the teacher on the twin; L: Gaussian-smoothed CE with the true labels. D on GPU 0, L on GPU 1, in parallel.
- Evaluation protocol: dEchorate, 20 clips per RIR, SNR 20 dB, seed 42, `config/reie_validation_speech_quick.txt`, `config/reie_train_noise.txt`, `scripts/eval_but.py`. Synthetic guard: first 1000 clips of the cached C2 synthetic test set (SNR U[5, 20], held-out C2 speech and noise); full n = 5000 at step 20 000.
- Definitions (ANSWERS.md 1, 9): d = median prediction(S7) − median prediction(S3) at a microphone position; sign accuracy = share of the 110 positions with d > 0. Within-microphone r on per-RIR medians, centred per position (gate); clip-level version not a gate. Edge fraction and r(angle), r(dist) on per-RIR medians. Arrays swapped = metadata of A1_M(k+5) for A0_Mk and vice versa, same room configuration (criterion 3). The next-microphone permutation of the pilot is reported for continuity, not a gate.

## Pre-flight

- Polarity: locked model raw MAE on `rir_target` 21.12° vs original twin 21.01° (same 191 RIRs): pass (≤ 1°).
- Teacher ceiling on `rir_target` (82 positions): sign accuracy 0.951; within-microphone r 0.676 on per-RIR medians (0.538 at clip level); pass after ANSWERS.md 9.
- D-film identity at step 0 (20 clips, five outputs): max |difference| 0.0 with metadata, 0.0 with `room_params=None`: pass. (D-film itself was cancelled.)
- σ_d / σ_c from 2000 twin clips of the training pairs: σ_d median 0.270, σ_c median 0.094.

## Final comparison (held-out S3 + S7, measured, 220 RIRs)

| model | raw | edge | sign acc | within-mic r | raw arrays swapped | E3 twin raw | synth guard 1000 | synth 5000 |
|---|---|---|---|---|---|---|---|---|
| locked (step 0) | 68.1 | 0.60 | 0.33 | -0.19 | 79.2 | 20.1 | 19.26 | 19.56 |
| D step 20 000 | 26.9 | 0.00 | 0.71 | 0.36 | 51.0 | 25.0 | 18.33 | 18.01 |
| L step 20 000 | 27.4 | 0.00 | 0.58 | -0.01 | 47.4 | 14.6 | 17.91 | 17.85 |

References on the same 220 RIRs: training-source constant (S0, S1, S2, S6) **45.77°** raw / 0.812 m (with S8: 43.16°); oracle per-microphone constant 11.53° (oracle, not a gate); twin-adapt pilot P-twin 56.1°, P-meas 44.6° (phase2.md); twin ceiling 20.4° (earlier) / 20.07° (locked model on the original twin of the 220 RIRs, this protocol run).

## Observations (computed from the tables; not verdicts)

- Arm D met criterion 1 (sign acc ≥ 0.75 and within-mic r ≥ 0.5) at step(s) 2 500 (0.87 / 0.56), 5 000 (0.85 / 0.64), 7 500 (0.77 / 0.54), but not at step 20 000.
- Arm L did not meet criterion 1 at any checkpoint.
- On the training sources (E4), L reaches 2.2° raw and D 32.4°. On the held-out sources the two are close (D 26.9°, L 27.4°), and L's within-microphone r is -0.01: L fits the training positions without ordering the held-out sources.
- D copies the teacher's twin errors on the training sources (per source × array table below; e.g. S1 on A0 is mirrored by both the teacher on the twin and D on the measured RIRs).

## Arm D over checkpoints

Evaluation 1, held-out S3 + S7 measured (220 RIRs; aligned = the 191-pair subset). Intermediate checkpoints are reported only; the verdict uses step 20 000.

| step | raw | raw RIR-med | folded | dist (m) | edge | r(angle) | r(dist) | sign acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | raw next-mic perm. (not a gate) | aligned raw | aligned edge | aligned sign acc | aligned within-mic r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 68.1 | 65.7 | 55.1 | 1.26 | 0.60 | -0.02 | -0.29 | 0.33 | -0.19 | -0.10 | 79.2 | 70.9 | 67.8 | 0.63 | 0.32 | -0.17 |
| 2500 | 24.6 | 20.2 | 19.2 | 0.54 | 0.00 | 0.59 | 0.51 | 0.87 | 0.56 | 0.35 | 49.3 | 29.6 | 25.2 | 0.00 | 0.89 | 0.60 |
| 5000 | 24.5 | 20.4 | 19.4 | 0.56 | 0.00 | 0.61 | 0.47 | 0.85 | 0.64 | 0.38 | 48.8 | 29.9 | 25.1 | 0.00 | 0.89 | 0.68 |
| 7500 | 23.4 | 19.5 | 19.4 | 0.57 | 0.00 | 0.63 | 0.45 | 0.77 | 0.54 | 0.34 | 49.8 | 29.0 | 24.1 | 0.00 | 0.82 | 0.60 |
| 10000 | 28.6 | 25.3 | 22.3 | 0.62 | 0.00 | 0.38 | 0.40 | 0.69 | 0.40 | 0.27 | 51.5 | 33.4 | 29.2 | 0.00 | 0.71 | 0.50 |
| 12500 | 26.9 | 23.0 | 21.8 | 0.60 | 0.00 | 0.49 | 0.39 | 0.73 | 0.39 | 0.22 | 50.9 | 31.9 | 27.5 | 0.00 | 0.74 | 0.50 |
| 15000 | 26.5 | 22.6 | 21.4 | 0.59 | 0.00 | 0.51 | 0.40 | 0.72 | 0.41 | 0.26 | 50.6 | 31.7 | 27.1 | 0.00 | 0.73 | 0.52 |
| 17500 | 26.6 | 23.3 | 21.8 | 0.58 | 0.00 | 0.48 | 0.41 | 0.74 | 0.37 | 0.25 | 51.0 | 31.9 | 27.2 | 0.00 | 0.76 | 0.50 |
| 20000 | 26.9 | 23.6 | 21.9 | 0.58 | 0.00 | 0.48 | 0.42 | 0.71 | 0.36 | 0.25 | 51.0 | 31.9 | 27.5 | 0.00 | 0.72 | 0.48 |

Evaluations 3–6: E3 = student on the original twin of S3 + S7 (220 RIRs); E4 = training sources S0, S1, S2, S6 measured (440 RIRs); E5 = distillation gap vs the locked model on the twin, 191 held-out pairs × 4 clips; E6 = synthetic guard.

| step | E3 twin raw | E3 twin edge | E4 train-src raw | E4 edge | E4 r(angle) | E5 gap KL | E5 gap emb | E5 gap trunk | E6 synth 1000 angle | E6 synth 1000 dist (m) | E6 synth 5000 angle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20.1 | 0.00 | 70.2 | 0.73 | 0.20 | 7.71 | 5.93 | 0.644 | 19.26 | 0.259 | 19.56 |
| 2500 | 30.1 | 0.00 | 30.2 | 0.00 | 0.66 | 1.52 | 0.67 | 0.547 | 20.15 | 0.255 | – |
| 5000 | 29.7 | 0.01 | 31.4 | 0.00 | 0.58 | 1.47 | 0.64 | 0.533 | 18.46 | 0.249 | – |
| 7500 | 24.2 | 0.01 | 29.6 | 0.00 | 0.63 | 1.57 | 0.61 | 0.524 | 18.27 | 0.243 | – |
| 10000 | 31.9 | 0.01 | 34.1 | 0.00 | 0.55 | 1.64 | 0.62 | 0.516 | 18.38 | 0.240 | – |
| 12500 | 26.1 | 0.01 | 32.8 | 0.00 | 0.56 | 1.59 | 0.61 | 0.514 | 18.44 | 0.228 | – |
| 15000 | 23.4 | 0.01 | 32.1 | 0.00 | 0.56 | 1.61 | 0.61 | 0.512 | 18.53 | 0.225 | – |
| 17500 | 24.7 | 0.01 | 32.2 | 0.00 | 0.57 | 1.58 | 0.61 | 0.511 | 18.35 | 0.222 | – |
| 20000 | 25.0 | 0.01 | 32.4 | 0.00 | 0.56 | 1.57 | 0.60 | 0.511 | 18.33 | 0.222 | 18.01 |

## Arm L over checkpoints

Evaluation 1, held-out S3 + S7 measured (220 RIRs; aligned = the 191-pair subset). Intermediate checkpoints are reported only; the verdict uses step 20 000.

| step | raw | raw RIR-med | folded | dist (m) | edge | r(angle) | r(dist) | sign acc | within-mic r | within-mic r clip (not a gate) | raw arrays swapped | raw next-mic perm. (not a gate) | aligned raw | aligned edge | aligned sign acc | aligned within-mic r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 68.1 | 65.7 | 55.1 | 1.26 | 0.60 | -0.02 | -0.29 | 0.33 | -0.19 | -0.10 | 79.2 | 70.9 | 67.8 | 0.63 | 0.32 | -0.17 |
| 2500 | 28.0 | 25.7 | 20.7 | 0.52 | 0.01 | 0.63 | 0.65 | 0.65 | 0.17 | 0.12 | 50.5 | 31.6 | 27.1 | 0.01 | 0.66 | 0.21 |
| 5000 | 25.0 | 22.4 | 19.0 | 0.54 | 0.01 | 0.65 | 0.63 | 0.73 | 0.27 | 0.18 | 50.0 | 29.5 | 23.8 | 0.01 | 0.77 | 0.34 |
| 7500 | 27.1 | 22.3 | 19.4 | 0.52 | 0.01 | 0.54 | 0.66 | 0.72 | 0.23 | 0.14 | 48.3 | 29.6 | 26.2 | 0.02 | 0.76 | 0.30 |
| 10000 | 29.2 | 27.3 | 21.1 | 0.53 | 0.00 | 0.59 | 0.57 | 0.58 | 0.07 | 0.09 | 49.3 | 32.1 | 28.2 | 0.01 | 0.60 | 0.08 |
| 12500 | 28.0 | 27.1 | 20.0 | 0.53 | 0.00 | 0.61 | 0.59 | 0.56 | -0.01 | 0.08 | 49.7 | 31.1 | 27.0 | 0.01 | 0.60 | 0.04 |
| 15000 | 26.9 | 24.5 | 19.0 | 0.53 | 0.00 | 0.54 | 0.60 | 0.64 | 0.07 | 0.09 | 47.1 | 29.7 | 25.9 | 0.01 | 0.63 | 0.07 |
| 17500 | 27.8 | 26.7 | 19.6 | 0.53 | 0.00 | 0.56 | 0.61 | 0.56 | -0.04 | 0.07 | 47.8 | 30.5 | 26.7 | 0.01 | 0.57 | -0.01 |
| 20000 | 27.4 | 25.9 | 19.2 | 0.53 | 0.00 | 0.54 | 0.61 | 0.58 | -0.01 | 0.07 | 47.4 | 30.1 | 26.3 | 0.00 | 0.59 | -0.01 |

Evaluations 3–6: E3 = student on the original twin of S3 + S7 (220 RIRs); E4 = training sources S0, S1, S2, S6 measured (440 RIRs); E5 = distillation gap vs the locked model on the twin, 191 held-out pairs × 4 clips; E6 = synthetic guard.

| step | E3 twin raw | E3 twin edge | E4 train-src raw | E4 edge | E4 r(angle) | E5 gap KL | E5 gap emb | E5 gap trunk | E6 synth 1000 angle | E6 synth 1000 dist (m) | E6 synth 5000 angle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20.1 | 0.00 | 70.2 | 0.73 | 0.20 | 7.71 | 5.93 | 0.644 | 19.26 | 0.259 | 19.56 |
| 2500 | 19.1 | 0.00 | 3.9 | 0.04 | 1.00 | 4.13 | 7.56 | 1.058 | 18.48 | 0.230 | – |
| 5000 | 13.8 | 0.00 | 2.8 | 0.03 | 1.00 | 4.51 | 9.94 | 1.057 | 17.71 | 0.229 | – |
| 7500 | 15.1 | 0.00 | 2.8 | 0.05 | 1.00 | 4.76 | 10.76 | 1.037 | 17.98 | 0.225 | – |
| 10000 | 14.4 | 0.00 | 2.5 | 0.03 | 1.00 | 5.35 | 10.18 | 0.982 | 18.51 | 0.216 | – |
| 12500 | 16.3 | 0.00 | 2.5 | 0.03 | 1.00 | 5.28 | 10.30 | 1.077 | 18.17 | 0.216 | – |
| 15000 | 14.6 | 0.00 | 2.2 | 0.03 | 1.00 | 5.38 | 12.69 | 1.051 | 18.26 | 0.214 | – |
| 17500 | 14.8 | 0.00 | 2.2 | 0.04 | 1.00 | 5.49 | 12.00 | 1.046 | 18.17 | 0.211 | – |
| 20000 | 14.6 | 0.00 | 2.2 | 0.03 | 1.00 | 5.53 | 12.18 | 1.049 | 17.91 | 0.211 | 17.85 |

## Per source and array at step 20 000

Held-out (evaluation 1), raw MAE / edge fraction:

| model | S3 | S7 | A0 | A1 | mean d A0 (true +20.5) | mean d A1 (true +25.7) |
|---|---|---|---|---|---|---|
| locked (step 0) | 79.6 / 0.75 | 56.6 / 0.45 | 75.0 / 0.64 | 61.3 / 0.57 | -68.9 | 17.0 |
| D | 33.2 / 0.00 | 20.5 / 0.00 | 24.7 / 0.00 | 29.0 / 0.00 | 27.3 | 1.6 |
| L | 15.2 / 0.00 | 39.6 / 0.00 | 35.8 / 0.00 | 19.0 / 0.00 | -17.9 | 13.6 |


Training sources (evaluation 4), raw MAE / edge fraction:

| model | S0 | S1 | S2 | S6 |
|---|---|---|---|---|
| locked (step 0) | 69.6 / 0.77 | 73.9 / 0.85 | 78.9 / 0.75 | 58.5 / 0.56 |
| D | 19.1 / 0.00 | 55.5 / 0.00 | 30.3 / 0.02 | 24.6 / 0.00 |
| L | 1.9 / 0.00 | 2.2 / 0.14 | 2.0 / 0.00 | 2.7 / 0.00 |


Training sources per source × array: does D reproduce the teacher's errors on the twin (e.g. mirrored S1 on A0)? 'Mirror share' = share of RIRs whose median prediction is closer to 180° − true than to the true angle.

| source | array | true angle (median) | locked on twin (aligned pairs): median pred / raw MAE / mirror share | D step 20 000 measured: median / raw / mirror | L step 20 000 measured: median / raw / mirror |
|---|---|---|---|---|---|
| S0 | A0 | 123.2 | 135.0 / 24.0 / 0.13 (n 55) | 136.5 / 22.6 / 0.09 | 126.0 / 2.4 / 0.00 |
| S0 | A1 | 156.6 | 163.0 / 16.2 / 0.07 (n 55) | 163.0 / 16.7 / 0.07 | 156.0 / 0.8 / 0.00 |
| S1 | A0 | 13.9 | 119.0 / 108.0 / 1.00 (n 50) | 117.0 / 107.4 / 1.00 | 12.0 / 1.5 / 0.00 |
| S1 | A1 | 31.9 | 34.0 / 5.8 / 0.02 (n 55) | 33.0 / 3.4 / 0.00 | 30.0 / 1.9 / 0.00 |
| S2 | A0 | 63.3 | 57.0 / 17.1 / 0.08 (n 49) | 55.0 / 16.2 / 0.09 | 61.5 / 1.9 / 0.00 |
| S2 | A1 | 90.6 | 126.0 / 36.9 / 0.49 (n 53) | 129.0 / 40.4 / 0.45 | 92.0 / 1.4 / 0.33 |
| S6 | A0 | 44.0 | 51.0 / 20.2 / 0.18 (n 49) | 50.0 / 27.0 / 0.31 | 44.0 / 0.5 / 0.00 |
| S6 | A1 | 68.6 | 61.8 / 9.9 / 0.02 (n 50) | 61.0 / 9.6 / 0.00 | 66.0 / 3.3 / 0.00 |

## Loss curves

![loss_synthetic.png](loss_synthetic.png)
![loss_real_D.png](loss_real_D.png)
![loss_real_L.png](loss_real_L.png)

## Commands and code

- Code: branch `twin-adapt`; training/evaluation code at `e01d892` + `d7228f6` (within-mic r on per-RIR medians); this report generated at `8c9c1e7` by `scripts/distill/report.py`.
- Pre-flight: `python scripts/distill/preflight.py identity teacher --device cuda:0` (GPU 0) and `... preflight.py sigma` (GPU 1).
- Launch: `bash scripts/distill/run_arms.sh` (D then D-film on GPU 0, L on GPU 1, one evaluation watcher per arm).
- D: `scripts/distill/train_distill.py --arm D --out /storage/reie/experiments/distill/D --device cuda:0`; L: `scripts/distill/train_distill.py --arm L --out /storage/reie/experiments/distill/L --device cuda:0` (run from the repo root, `CUDA_VISIBLE_DEVICES` = 0 / 1).
- Step 0: `python scripts/distill/eval_distill.py one --arm L --ckpt <locked best.tar> --out /storage/reie/experiments/distill/step0 --full`.
- D's checkpoints 12 500–20 000 were evaluated by `scripts/distill/eval_post.py` (same `evaluate`), split over both GPUs after D-film was cancelled; L's by its watcher.
- Trainable parameters: D 3,212,256 / 3,498,090; L 3,212,256.
- Per-RIR prediction CSVs: `/storage/reie/experiments/distill/{step0,D,L}/…/per_entry_preds.csv`; per-checkpoint summaries: `reports/distill/evals/`.
