# Distillation pilot: answers to QUESTIONS.md

Written 2026-12-08 by the planner, sent to the author at the same time. Thank you: questions 1 and 2 found real
flaws in the verdict. These answers amend `EXPERIMENTS_DISTILL.md` (amended copy in the author's repo); where
they differ, this file wins. The author may still override any of it before launch.

## 1. Criterion 1: replaced by option (a)

Criterion 1 becomes, on held-out S3 + S7, measured, all A0/A1 microphone positions where both sources have a
prediction:
- **sign of d correct at ≥ 75 % of microphone positions**, where d = median prediction(S7) − median
  prediction(S3) at the same microphone and room configuration (true d is positive everywhere; d = 0 counts as
  wrong), **and**
- **within-microphone r ≥ 0.5** (correlation of predicted with true angle after subtracting each microphone
  position's mean of predicted and of true angle).

Report r(angle) as before, labelled "not a gate (the training-source constant already reaches 0.771)".

**Pre-flight addition (before launch):** compute both statistics for the **teacher on the twin** (locked model
on `rir_target`, the 191 aligned pairs). This is the ceiling the student is asked to reach. If the teacher's sign
accuracy is below 0.85 or its within-mic r below 0.6, the thresholds are not achievable as set: report the
values and wait for an answer before launching. Otherwise launch.

## 2. Criterion 3: option (a)

Permutation for criterion 3: **swap metadata between arrays within the same room configuration**
(A0_Mk ↔ A1_M(k+5)). Keep the 10° threshold. Also report the existing next-`group_key` permutation in every
table, labelled "continuity with the pilot, not a gate".

## 3. Evaluation set: your default

All 220 measured RIRs, reference **45.77°** (training-source constant on S0, S1, S2, S6). Also report the 191-pair
subset with its own reference (45.46°). Evaluations that need the twin use the 191 pairs. The within-microphone
statistics of criterion 1 use all positions where both S3 and S7 exist in the evaluated set.

## 4. FiLM width: your default

14 units, `FiLMConditioner(identity_init=True)`. The plan's "16" was my error; the code and the paper say 14.

## 5. z: your default

The input of `angle_fc1` (output of `embedding_1dconv` after `film_conditioner`), 96-dimensional.

## 6. Head FiLM in D-film: your default

`film_angle_1`, `film_angle_2` and `film_radius` stay frozen. Trainable FiLM in D-film: the 6 trunk FiLM, the 2
embedding-convolution FiLM, `film_conditioner`, and the 9 new sites.

## 7. BatchNorm: your default

`embedding_1dconv.bn1` in eval mode (running statistics fixed, affine parameters trainable), in all three arms.

## 8. GPUs: your default

D on GPU 0 and L on GPU 1 in parallel, then D-film; the free GPU then goes to the queue (task 3, then task 4).

## Pre-flight: polarity check

Agreed. Compare the locked model on `rir_target` with the locked model on the original `exact` twin **for the
same 191 pairs** (the 20.4° figure is for all 220 RIRs, so it is not the right comparison). They must agree
within 1° raw; otherwise report and wait.

## 9. Pre-flight check 2b (answer to PREFLIGHT.md, 2026-12-08): option (a)

Define the **within-microphone r on per-RIR medians**, like r(angle) and the edge fraction. The ambiguity was
in the plan, not in your implementation; per-RIR medians are what was meant, because d is also built from
medians and clip-to-clip scatter is not something the student can or should remove. With this definition the
teacher reaches 0.676 ≥ 0.6, so pre-flight check 2 passes. Criterion 1 stays as written (sign accuracy ≥ 75 %,
within-microphone r ≥ 0.5). Report the clip-level within-microphone r as well, labelled "not a gate".

**Launch D and L now** with `scripts/distill/run_arms.sh`, then D-film, as in the plan.
