# Why do the composite heads distil worse? Sharpness and sensitivity checks (evaluation only)

For the worker. Written 2026-12-22 by the planner, agreed with the author. **No training.** It uses the H0 caches,
the headroom heads and existing step-5000 checkpoints.

## Why

In item 21, the composites C-3 and C-4c clean the trunk exactly as well as E1 arm D: the held-out L_trunk gap is
0.51–0.52 for all three on folds 1–4, seed 2024. Yet their output gap (L_KL) is 1.4× and 2.7× D's. Their ordering
is also much worse (mean r over 8 units: D +0.47, C-3 +0.13, C-4c −0.16). C-3 has the locked model's architecture,
so two causes are mixed:
1. heads refitted on a frozen feature map (C-3 and C-4c), which are either over-confident or intolerant of feature
   drift;
2. attention over frequency (C-4c only), which may be brittle in itself.

These checks separate the two. They decide which repair, if any, is worth a distillation run.

## Heads

All applied to `x_CTF` (the input of the embedding stage) with the same 7 metadata entries:
- **locked:** the locked model's own embedding stage and heads (as in the H0 cache check);
- **C-3 s2024**, **C-3 s2025**, **C-4c s2024**, **C-4c s2025:** the headroom heads
  (`/storage/reie/experiments/embedding/H1/<variant>_s<seed>/best.pt`), in eval mode.

## S1. Sharpness

On the cached **dEchorate HT twins** (685 RIRs × 20 clips) and the cached **standard synthetic test** (5 000 clips),
per head report:
- mean entropy of the angle softmax (nats), at τ = 1 and at τ = 2 (the L_KL temperature);
- mean maximum probability;
- the same two quantities for the distance head;
- angle MAE (as a check against `headroom.md`).

## S2. Sensitivity to the real residual

**Residuals.** For each of these students, use the step-5000 checkpoints of **folds 1–4, seed 2024**:
- E1 arm D;
- item 21 C-3;
- item 21 C-4c.

For every held-out measured clip of the fold (E1 test protocol: 20 clips per RIR, SNR 20 dB, seed 42), compute:
- the student's `x_CTF` on the measured clip;
- the locked backbone's `x_CTF` on the HT twin of the same RIR, with the same speech, noise and SNR;
- **Δ = student x_CTF − teacher x_CTF.**

Clips must be matched by RIR and clip index. If the cached twin features cannot be matched one to one, recompute
the teacher's `x_CTF` live. State which you did in the report.

**The cross table.** Apply every head to `x_twin + Δ` and to `x_twin`, for every residual source (E1 D, C-3, C-4c).
Report, per head × residual source, pooled over the 4 folds:
- mean KL(head(x_twin) ‖ head(x_twin + Δ)) on the angle output at τ = 2;
- mean absolute change of the predicted angle (argmax, degrees);
- within-microphone r of head(x_twin + Δ) against the true angles (per-RIR medians, as in E1), and units correct
  out of 8.

Each cell answers one question: if this head received this student's trunk error, how much would its output move?

**Random control.** For the E1 D residual only, replace Δ by Gaussian noise with the same per-clip Frobenius norm,
and report the same three numbers per head.

**Scale.** Report ‖Δ‖ / ‖x_twin‖ (median over clips) for each residual source.

## Readings (fixed in advance)

Each reading is computed with the seed-2024 heads, then repeated with the seed-2025 heads. A reading holds only if
it holds for both seeds.
- **Over-confident:** a refitted head's mean angle entropy on the twins (τ = 1) is ≤ 0.75 × the locked head's.
- **Frozen-fit brittleness:** a refitted head's mean KL under the **E1 D residual** is ≥ 1.5 × the locked head's.
- **Attention brittleness:** C-4c's mean KL under the E1 D residual is ≥ 1.5 × C-3's.

The report names which of these hold, and then the direction:

| Holds | Direction |
|---|---|
| over-confident (with or without frozen-fit brittleness) | refit heads with stronger smoothing or temperature, then re-check S1/S2 before distilling |
| frozen-fit brittleness, not attention brittleness | refit heads with feature-noise robustness, then re-check S2 before distilling |
| attention brittleness | drop 4c for distillation; only end-to-end integration remains |
| none | the cause is inside distillation (e.g. the trainable embedding stage drifting); cheap head repairs are not supported |

Several can hold together; then list all matching directions.

## Report

Code: `scripts/embedding/sensitivity.py`. Report: `reports/embedding/sensitivity.md`. Put the readings and their
directions at the top, then the S1 table and the S2 cross table (head × residual source), followed by a STATUS line.
