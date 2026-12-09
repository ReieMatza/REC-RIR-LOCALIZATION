# Distillation, bigger and harder: D-big and L-big

For the worker. Written 2026-12-09 by the planner, agreed with the author. Follows `EXPERIMENTS_DISTILL.md`
(the D/L pilot). **D-film is cancelled.** Everything not stated here is as in `EXPERIMENTS_DISTILL.md`
(teacher, student, clip construction, loss definitions, BatchNorm in eval mode, synthetic replay, evaluation
protocol, reporting channel).

## Why

At its best checkpoints the pilot's D localized new source positions on measured A0/A1 responses about as well as
the locked model does in simulation, and the label-trained control L did not. But the task was easy (every room
and microphone seen in training, held-out angles between trained ones), the data small (416 pairs), and D
declined after step 7 500. This run uses about four times the data and tests three levels of novelty, including
microphones **and** sources the student has never heard.

## 0. Finish the pilot first

Let D and L run to step 20 000 as planned, apply the pilot's verdict to the last checkpoint as written, and write
`reports/distill/report.md` (including per-source tables for the training sources, to check whether the teacher's
mirrored S1 cases on A0 are what D learned). Do not start D-film. Then start this plan on both GPUs.

## 1. Data

Use the existing pair files (`rir` = measured, `rir_target` = aligned twin), only pairs that passed the 2 ms
alignment check.

**Training** (both arms, identical pairs):

| group | pair files | arrays / rooms | sources |
|---|---|---|---|
| G1 near-wall | `twin-adapt-pairs/dechorate-arr01` | **A1 only** | S0, S1, S2, S6 |
| G2 other arrays | `twin-adapt-pairs/dechorate-arrX` | arrays 2–5 | S0, S1, S2, S6 |
| G3 BUT | `twin-adapt-pairs/but-all` | C236, L207, L212, Q301 | all |

- **Never in training:** array A0; sources S3 and S7 (on any array); S8 (anywhere); any other BUT room.
- **Valid labels only:** drop pairs whose source is behind the microphone in the rotated frame (source y below
  microphone y), because their angle has no label in [0°, 180°]. This keeps both arms on the same pairs.
- **Teacher-error filter (G1 only):** evaluate the locked model on the twin (`rir_target`) of every G1 training
  pair with the dEchorate protocol; drop pairs whose per-RIR median prediction is more than 20° from the true
  angle. Applied to both arms. Report how many pairs are dropped, per source.
- Report the final number of pairs per group.

**Sampling.** Every batch is 50 % synthetic replay (as in the pilot) and 50 % real pairs; the real half is drawn
one third from each group G1, G2, G3 (with replacement within a group).

**Test** (dEchorate, measured, no fine-tuning, dEchorate protocol):

| set | RIRs | new to the student |
|---|---|---|
| T1 | A1 × S3, S7 | source positions |
| T2 | A0 × S0, S1, S2, S6 | microphone positions (a whole array) |
| **T3** | **A0 × S3, S7** | **microphones and sources: the main test** |

## 2. Arms

| arm | loss on the real pairs |
|---|---|
| **D-big** | G1: L_KL + L_emb + L_trunk. G2 and G3: L_emb + L_trunk only (their microphones are not near a wall, so the teacher's position output is not trusted there, but its internal representation is still the target). |
| **L-big** | the original localization losses with the **true** labels, on all training pairs; no teacher. |

Trainable parts, heads frozen, FiLM applied but frozen, BatchNorm in eval mode: as arm D of the pilot.
σ_d and σ_c: recompute from 2000 twin clips drawn equally from G1, G2, G3 training pairs, save before training.

## 3. Training

As the pilot (AdamW, lr 1e-4, effective batch 4, seed 2024, clipping as in the locked config), except:
**7 500 optimizer steps**, cosine from 1e-4 to 1e-6 over those 7 500 steps; checkpoints at 2 500, 5 000 and
7 500 (and step 0). **D-big on GPU 0 and L-big on GPU 1 in parallel.** Judged on the step-7 500 checkpoint only.

## 4. Pre-flight (do not wait unless a check fails to run)

1. Teacher on the twin of T1, T2, T3 (aligned pairs): raw angle MAE, edge fraction, pairwise order accuracy and
   within-microphone r (definitions in section 5). These are the ceilings; they set the thresholds of criterion 1.
2. Pair counts and the teacher-error filter (section 1).
3. Sampling check: 1000 drawn real samples split about evenly over G1, G2, G3.

## 5. Evaluation (every checkpoint, including step 0)

For each of T1, T2, T3: raw angle MAE (clip level and per-RIR median), folded angle MAE, distance MAE, edge
fraction, r(angle), r(distance); per source; and:
- **pairwise order accuracy:** at each microphone position (room configuration × microphone), for every pair of
  test sources whose true angles differ by at least 10°, whether the per-RIR median predictions are in the same
  order as the true angles; the share of correct pairs over all positions. (For T1 and T3 this is the sign
  accuracy of d from the pilot.)
- **within-microphone r:** as in the pilot, on per-RIR medians (clip-level version reported, not a gate).
- **metadata swapped between arrays** within the same room configuration (A0_Mk ↔ A1_M(k+5)).
- references on the same RIRs:
  - the locked model (step 0);
  - the teacher on the twin (ceiling);
  - the **global constant** (median of the true angles and distances of all G1 training pairs);
  - for T1 only, the training-source constant per position (median of the G1 training labels at that A1
    position);
  - the oracle constant per position (median of the test labels themselves), labelled "oracle, not a gate".

Also: student on the twin of T1–T3; the training groups G1, G2, G3 (memorisation check); the distillation gap on
T1–T3; synthetic guard (1000-RIR subset every checkpoint; full test set at step 7 500).

After each checkpoint: one `STATUS.md` line per arm with, for T3 and T1: raw, edge, pairwise order accuracy,
within-microphone r, raw with arrays swapped; plus the synthetic guard. Push.

## 6. Verdict (step 7 500, fixed in advance)

Main test **T3**, without S8 (S8 is not in any test set):
1. pairwise order accuracy ≥ min(0.75, 0.8 × teacher ceiling) **and** within-microphone r ≥ min(0.5, 0.75 ×
   teacher ceiling), ceilings from pre-flight 1 on T3;
2. raw angle MAE below the global constant, and edge fraction ≤ 0.25;
3. metadata swapped between arrays at least 10° worse (raw) than correct metadata;
4. synthetic guard at most 2° above the locked model on the same subset;
5. D-big only: within-microphone r at least 0.2 higher than L-big's on T3.

**Pass:** all that apply. **Partial:** criterion 1 or 2 met but not all. **Fail:** otherwise.
Give the same verdict lines, as secondary results, for T1 (with the training-source constant as the reference
of criterion 2) and T2.

## 7. Report

`reports/distill-big/report.md` on branch `twin-adapt`: verdict lines at the top (T3 main, then T1, T2), pre-flight
results, one table per arm over the checkpoints for T1, T2, T3, the comparison table D-big / L-big / D and L of
the pilot / references, per-source tables, loss curves (every term), exact commands and commit hash. Per-RIR
prediction CSVs under `/storage/reie/experiments/distill-big/`.

Stop after the report. No further training without the author's go-ahead. While the GPUs are busy, continue
with the no-GPU queue (round-2 reports).
