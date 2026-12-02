# Phase 2 — pilot on dEchorate

**Verdict: Gate G2 FAILS (criteria 1, 2, 3a pass; 3b and 4 fail). Phase 4 is not started.** P-twin learned
the twin targets (held-out twin-target loss −40 %) without hurting synthetic localization, and it reduced the
collapse to the edges (edge fraction 0.60 → 0.26 on S3 + S7). But its raw angle error on the held-out sources
(56.1°) stays far above the training-source constant (43.2°), and the control P-meas, trained on measured
targets, gets lower errors (44.6°) and almost no edge collapse. Neither arm localizes the held-out sources: the
correlation of predicted with true angle is +0.21 (P-twin) and +0.03 (P-meas), and permuting the metadata
changes the error by less than 2°.

Code: branch `twin-adapt`, commit `5eb9dc8` (evaluation) on top of `ae4071a` (training code used by both arms).

## Setup (as 2.1, with the recorded deviations)

- Start: locked `best.tar` (epoch 40). `freeze_loc_readout = true`, `freeze_loc_readout_film = "apply"`
  (FiLM applied with the real metadata, frozen), `freeze_loc_readout_bn_eval = true`. Log: *training 3 138 144 /
  3 498 090 parameters (89.7 %); frozen 62 tensors (angle_fc\*, radius_head, embedding_1dconv, all FiLM); 1 BatchNorm
  layer kept in eval mode; FiLM APPLIED (frozen)*. Check on `epoch8.tar` of both arms: all 73 frozen
  tensors (incl. BatchNorm statistics) bit-identical to `best.tar`; all 473 trainable tensors changed.
- **Batch:** per-GPU batch 2 × 2-step gradient accumulation = effective batch 4 (batch 4 does not fit on one RTX
  6000 Ada; peak 36.6 GB at batch 2). One arm per GPU, in parallel.
- Data: 100 000 synthetic `.npz` of the locked training list (localization CSV kept) + 1021 `dechorate-arrX` pair
  files of S0, S1, S2, S6, S8 (after the 2 ms rule), repeated ×98 → 50.0 % pairs. Speech: fixed 10 000-file
  subset (seed 0) of the locked training speech list, so one epoch = 2500 optimizer steps.
- lr 1e-4, cosine to 1e-6 over 20 000 steps, AdamW, loss weights 1. 8 epochs = **20 000 steps** reached in
  4.4 h (P-twin) and 4.2 h (P-meas), validation included; the 12 h cap was not hit. Checkpoint every 2500 steps.

## Results
### Per checkpoint

Held-out twin-target loss = cln + rvb + rec (RIMag) on 1536 fixed clips of 625 held-out-source pair files (S3, S7 on A0–A5). Synthetic guard = first 1000 clips of the cached round-2 synthetic test set. dEchorate = A0/A1, sources S3 + S7 (220 RIRs × 20 clips), no fine-tuning; *clip* = clip-level MAE, *RIR* = MAE of per-RIR median predictions; *perm* = metadata permuted between microphone positions (eval_but `film_mode=shuffle`), clip-level raw.

| arm | ckpt (step) | held-out loss | Δ vs step 0 | cln / rvb / rec | synth angle (°) | synth dist (m) | raw clip | raw RIR | folded clip | dist clip (m) | edge | r(angle) | perm raw clip | S3 raw | S7 raw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| locked | step 0 (0) | 1.1099 | +0.0 % | 0.227 / 0.566 / 0.317 | 19.26 | 0.259 | 68.1 | 65.7 | 55.1 | 1.26 | 0.60 | -0.02 | 70.9 | 79.6 | 56.6 |
| P-twin | epoch1 (2500) | 0.6918 | -37.7 % | 0.125 / 0.317 / 0.249 | 18.35 | 0.236 | 60.6 | 59.1 | 44.5 | 1.34 | 0.35 | -0.16 | 61.1 | 72.9 | 48.2 |
| P-twin | epoch2 (5000) | 0.6828 | -38.5 % | 0.123 / 0.314 / 0.245 | 18.82 | 0.230 | 57.5 | 56.5 | 44.1 | 1.25 | 0.32 | +0.11 | 59.4 | 68.0 | 47.0 |
| P-twin | epoch3 (7500) | 0.6722 | -39.4 % | 0.118 / 0.310 / 0.244 | 18.08 | 0.252 | 57.9 | 56.6 | 43.9 | 1.21 | 0.33 | +0.07 | 59.4 | 69.6 | 46.2 |
| P-twin | epoch4 (10000) | 0.6682 | -39.8 % | 0.116 / 0.309 / 0.243 | 18.12 | 0.225 | 57.1 | 54.6 | 41.8 | 1.14 | 0.24 | +0.13 | 58.5 | 66.8 | 47.4 |
| P-twin | epoch5 (12500) | 0.6662 | -40.0 % | 0.115 / 0.308 / 0.243 | 18.08 | 0.215 | 61.0 | 59.1 | 45.9 | 1.16 | 0.33 | +0.16 | 62.7 | 71.1 | 50.9 |
| P-twin | epoch6 (15000) | 0.6637 | -40.2 % | 0.114 / 0.307 / 0.243 | 18.46 | 0.226 | 56.3 | 54.6 | 43.5 | 1.15 | 0.33 | +0.26 | 58.3 | 65.7 | 46.8 |
| P-twin | epoch7 (17500) | 0.6630 | -40.3 % | 0.113 / 0.307 / 0.243 | 17.99 | 0.210 | 57.3 | 55.4 | 43.5 | 1.18 | 0.28 | +0.20 | 58.9 | 66.5 | 48.0 |
| P-twin | epoch8 (20000) | 0.6635 | -40.2 % | 0.114 / 0.307 / 0.242 | 18.03 | 0.214 | 56.1 | 54.1 | 42.5 | 1.16 | 0.26 | +0.21 | 57.7 | 65.0 | 47.2 |
| P-meas | epoch1 (2500) | 1.1230 | +1.2 % | 0.221 / 0.566 / 0.336 | 19.01 | 0.238 | 52.4 | 51.0 | 36.2 | 1.27 | 0.16 | -0.09 | 51.9 | 56.8 | 48.0 |
| P-meas | epoch2 (5000) | 1.1164 | +0.6 % | 0.207 / 0.566 / 0.343 | 18.80 | 0.235 | 50.1 | 47.8 | 35.0 | 1.23 | 0.15 | -0.03 | 50.1 | 53.9 | 46.4 |
| P-meas | epoch3 (7500) | 1.1418 | +2.9 % | 0.231 / 0.566 / 0.344 | 17.72 | 0.256 | 46.9 | 44.1 | 32.2 | 1.15 | 0.11 | +0.04 | 47.0 | 50.7 | 43.1 |
| P-meas | epoch4 (10000) | 1.1346 | +2.2 % | 0.227 / 0.567 / 0.341 | 17.78 | 0.225 | 46.1 | 44.8 | 29.9 | 1.14 | 0.11 | -0.04 | 45.3 | 48.9 | 43.3 |
| P-meas | epoch5 (12500) | 1.1320 | +2.0 % | 0.224 / 0.567 / 0.341 | 18.67 | 0.223 | 48.8 | 47.0 | 31.8 | 1.12 | 0.11 | -0.05 | 47.9 | 49.4 | 48.2 |
| P-meas | epoch6 (15000) | 1.1364 | +2.4 % | 0.222 / 0.567 / 0.348 | 18.47 | 0.219 | 44.2 | 42.2 | 29.6 | 1.10 | 0.09 | +0.05 | 44.0 | 46.1 | 42.2 |
| P-meas | epoch7 (17500) | 1.1342 | +2.2 % | 0.224 / 0.566 / 0.344 | 17.92 | 0.211 | 45.2 | 43.7 | 30.2 | 1.13 | 0.09 | +0.02 | 44.5 | 46.9 | 43.5 |
| P-meas | epoch8 (20000) | 1.1361 | +2.4 % | 0.223 / 0.567 / 0.346 | 17.95 | 0.214 | 44.6 | 42.0 | 29.8 | 1.12 | 0.08 | +0.03 | 44.2 | 46.5 | 42.6 |

References on the same 220 RIRs: **training-source constant 43.16° raw / 33.69° folded / 0.90 m** (gate reference); oracle per-microphone constant of the same RIRs 11.53° / 0.60 m (oracle, not a gate); simulated twin 20.37° clip / 18.33° RIR, edge 0.00 (ceiling).

### All A0/A1 sources (partly seen: S0, S1, S2, S6, S8 were training sources on arrays A2–A5)

| model | subset | n RIRs | raw clip | raw RIR | folded clip | dist clip (m) | edge | r(angle) | r(dist) | oracle per-mic constant | perm raw clip |
|---|---|---|---|---|---|---|---|---|---|---|---|
| locked (step 0) | overall | 748 | 79.6 | 78.4 | 39.8 | 0.96 | 0.69 | -0.04 | +0.56 | 38.0 | 80.9 |
| locked (step 0) | without_S8 | 660 | 69.6 | 67.4 | 44.2 | 1.01 | 0.70 | +0.21 | +0.49 | 34.8 | 72.7 |
| P-twin epoch8 | overall | 748 | 69.9 | 69.0 | 33.1 | 0.96 | 0.42 | +0.02 | +0.54 | 38.0 | 72.3 |
| P-twin epoch8 | without_S8 | 660 | 60.5 | 58.8 | 35.6 | 0.93 | 0.46 | +0.25 | +0.50 | 34.8 | 64.1 |
| P-meas epoch8 | overall | 748 | 59.5 | 57.9 | 24.4 | 0.92 | 0.23 | +0.01 | +0.58 | 38.0 | 61.3 |
| P-meas epoch8 | without_S8 | 660 | 49.2 | 47.2 | 26.1 | 0.93 | 0.19 | +0.27 | +0.54 | 34.8 | 51.9 |

Per source, raw clip-level MAE (°) / edge fraction:

| model | S0 | S1 | S2 | S3 | S6 | S7 | S8 |
|---|---|---|---|---|---|---|---|
| locked (step 0) | 70.0 / 0.80 | 74.6 / 0.86 | 78.9 / 0.75 | 79.2 / 0.75 | 58.0 / 0.54 | 56.9 / 0.47 | 154.5 / 0.66 |
| P-twin epoch8 | 71.4 / 0.81 | 64.2 / 0.80 | 72.6 / 0.60 | 64.7 / 0.44 | 42.5 / 0.02 | 47.4 / 0.07 | 141.0 / 0.18 |
| P-meas epoch8 | 63.2 / 0.43 | 61.0 / 0.52 | 50.3 / 0.05 | 46.2 / 0.05 | 30.8 / 0.00 | 43.9 / 0.12 | 136.5 / 0.48 |

Per array, raw clip-level MAE (°):

| model | A0 | A1 |
|---|---|---|
| locked (step 0) | 79.9 | 79.3 |
| P-twin epoch8 | 68.5 | 71.3 |
| P-meas epoch8 | 58.5 | 60.4 |

(The held-out S3 + S7 run and the all-sources run draw their speech clips per subset, so the S3 / S7 numbers
differ slightly between the two tables, e.g. locked S3 79.6° vs 79.2°.)

## Gate G2 (last P-twin checkpoint, epoch8 = step 20 000)

Criterion 3 uses the author's revision of 2026-12-01 (training-source constant). Raw MAE in the gate is clip-level.

| criterion | value | threshold | result |
|---|---|---|---|
| 1. held-out twin-target loss ≥ 10 % below step 0 | 0.6635 vs 1.1099 (−40.2 %) | ≤ 0.9989 | **pass** |
| 2. synthetic guard ≤ locked + 2° (same 1000 clips) | 18.03° (locked 19.26°) | ≤ 21.26° | **pass** |
| 3a. edge fraction, A0/A1 S3 + S7 | 0.26 | ≤ 0.35 | **pass** |
| 3b. raw angle MAE below training-source constant | 56.1° clip (54.1° RIR) | < 43.16° | **fail** |
| 4. P-twin ≥ 5° below P-meas (raw, S3 + S7) | 56.1° vs 44.6° (RIR: 54.1° vs 42.0°) | ≤ 39.6° | **fail** |

As originally written (oracle constant 11.53°), criterion 3b would also fail. Under any reading, criterion 4
fails: the control is better than the method.

**Consequence (2.4):** phase 4 is not started. Phase 0 (no gate) resumed at 06:10 UTC on both GPUs; phase 3
follows it.

## Observations (no further claims)

1. **Twin targets are learned quickly; localization moves little.** P-twin's held-out loss drops 38 % within the
   first 2500 steps and then plateaus (−40 %). Over the same checkpoints its S3 + S7 raw MAE fluctuates between
   56° and 61° with no trend after epoch 2.
2. **P-meas lowers the error without localizing.** Its raw MAE falls 68 → 45°, and its edge fraction falls
   0.60 → 0.08. But the correlation with the true angle stays ≈ 0 (−0.09…+0.05), and with permuted
   metadata the error is the same or lower (44.2° vs 44.6°). That fits predictions pulled toward mid-range
   angles, not a gain in localization. Its error is close to the training-source constant (43.2°), which is
   what a position-independent prediction near the typical angle would score.
3. **P-twin's gain is mostly on the omnidirectional sources.** On all A0/A1 sources: S6 58.0 → 42.5° (edge 0.54 →
   0.02), S7 56.9 → 47.4°, S8 edge 0.66 → 0.18. The directional sources S0–S3 stay at 64–73° with edge fractions
   0.44–0.81.
4. **Synthetic performance did not degrade in either arm** (guard 17.7–19.0° vs locked 19.26°; distance
   0.21–0.26 m vs 0.259 m).
5. Distance MAE on S3 + S7 is unchanged or slightly worse in both arms (1.26 → 1.16 / 1.12 m), still above the
   training-source constant (0.90 m).

## Exact commands

```
python scripts/twin_adapt/make_pilot_configs.py
CUDA_VISIBLE_DEVICES=<gpu> timeout 12h torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py \
  -c config/twin-adapt/pilot-<twin|meas>-1gpu.toml -p /storage/reie/experiments/twin-adapt/pilot-<twin|meas> \
  -s /storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar
python scripts/twin_adapt/eval_ckpt.py heldout-loss|synth-guard --ckpt <ckpt> --out <dir>
python scripts/twin_adapt/eval_ckpt.py dechorate --subset heldout|all --ckpt <ckpt> --out <dir>
python scripts/twin_adapt/g2_decide.py        # -> phase2/g2.json
```
(driven by `scripts/twin_adapt/run_pilot_chain.sh` and `redo_pilot_heldout_evals.sh`; Python =
`/storage/reie/.venv_custom_ssh/bin/python`, run from the repo root)

## Incidents and deviations

- First launch at batch 4 ran out of GPU memory (both arms, no checkpoint written). Relaunched at batch 2 × 2.
- The frozen embedding's BatchNorm running statistics drifted in the first smoke test. Fixed before the real
  runs (`freeze_loc_readout_bn_eval`); verified on the final checkpoints.
- The first held-out S3 + S7 dEchorate evaluation failed for every checkpoint: the subset tree used directory
  symlinks, which `Path.rglob` does not follow. Fixed and re-run for all 17 checkpoints before G2 was computed.
  The held-out loss, synthetic guard and all-sources evaluations were not affected.
- All-sources evaluation was run only for step 0 and the two last checkpoints (each takes ~30 min); held-out
  S3 + S7 (normal and permuted) for every checkpoint.

## Not done

- P-twin-small (optional arm): not run. G2 failed on criterion 4, and phase 4 is not starting, so its result
  would not change any decision; GPU time went to phase 0 and phase 3.
