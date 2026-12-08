# Distillation pilot: pre-flight checks

Written 2026-12-08 by the worker. Code: commit `e01d892` (`scripts/distill/preflight.py`); results:
`/storage/reie/experiments/distill/preflight/preflight.json`.

**Result: checks 1, 3 and 4 pass. Check 2 fails on the within-microphone r, so, as ANSWERS.md and the plan say,
no arm has been launched. A decision is needed (question at the end).**

Protocol for checks 1 and 2:
- locked model (`best.tar`, epoch 40, locked config);
- dEchorate protocol: 20 clips per RIR, SNR 20 dB, seed 42, `config/reie_validation_speech_quick.txt`,
  `config/reie_train_noise.txt`, `scripts/eval_but.py`;
- the 191 aligned S3 + S7 pairs. 82 microphone positions have both S3 and S7 among them.

| check | result | threshold | pass |
|---|---|---|---|
| 1. polarity: raw MAE on stored twin `rir_target` vs original `exact` twin, same 191 RIRs | 21.12° vs 21.01° (difference 0.11°); edge 0.005 / 0.005; r(angle) 0.711 / 0.710 | ≤ 1° | **yes** |
| 2a. teacher on `rir_target`: sign accuracy of d | 0.951 (82 positions) | ≥ 0.85 | yes |
| 2b. teacher on `rir_target`: within-microphone r (clip level, as implemented) | **0.538** | ≥ 0.6 | **no** |
| 3. D-film identity at step 0, 20 clips, all five outputs | max \|difference\| 0.0 with metadata and 0.0 with `room_params=None` (36 new tensors = 9 sites) | < 1e-5 | yes |
| 4. σ_d, σ_c from 2000 twin clips of the training pairs | σ_d 0.034–0.718 (median 0.270); σ_c 0.059–0.315 (median 0.094); `/storage/reie/experiments/distill/sigma.pt` | — | done |

On the original `exact` twin of the same 191 RIRs the teacher gives the same picture: sign accuracy 0.951,
clip-level within-microphone r 0.547.

## Why check 2b fails

The teacher gets the direction of S7 − S3 right at 95 % of positions, but it overshoots on A0:
- mean predicted d: +40.7° on A0 (true +20.5°) and +27.3° on A1 (true +25.7°);
- the predictions also scatter from clip to clip: the median standard deviation over the 20 clips of one RIR is
  8.4°.

The plan defines the within-microphone r as "the correlation between predicted and true angle after subtracting,
at each position, the mean predicted and the mean true angle of its RIRs". It does not say whether the
correlation is taken over clips or over RIRs. I implemented it over **clips**. That includes the clip-to-clip
scatter, which no student can remove. Computed over **per-RIR medians**, the way `r(angle)` and the edge
fraction are already computed in these tables (`eval_ckpt.block`), the teacher reaches:

| teacher | within-mic r, clip level | within-mic r, per-RIR medians | sign accuracy |
|---|---|---|---|
| on `rir_target` (191 pairs, 82 positions) | 0.538 | **0.676** | 0.951 |
| on original `exact` twin (same 191) | 0.547 | **0.676** | 0.951 |

## Decision needed

Options, my preference first:
- **(a)** Define the within-microphone r on **per-RIR medians** (consistent with r(angle) and the edge fraction).
  The teacher then gives 0.676 ≥ 0.6, the check passes, and criterion 1 stays as written (≥ 0.5). Clip-level
  values would still be reported.
- (b) Keep the clip-level definition and lower both thresholds. For example, the pre-flight threshold to 0.5 and
  criterion 1 to 0.4, about 75 % of the teacher's 0.54.
- (c) Another choice by the planner or author.

Meanwhile:
- The locked model's step-0 evaluation (shared by all arms) is running on GPU 1.
- The code is ready. With the launcher `scripts/distill/run_arms.sh`, D and L can start within minutes of an answer.
- Nothing else is waiting on the GPUs.
