# Is adaptation limited by the measured data? Coverage, learning curve, loudspeaker type

Written by the worker. Plan: `reports/data-limit/EXPERIMENTS_DATA_LIMIT.md`. A and B use the existing distill-cv predictions (details in `AB.md`); C and D are new arm-D runs of 2 500 steps (W&B group `data-limit`).

## Readings

- **A (D, fixed in advance): coverage does NOT explain the failures.** order both inside 0.48 (≥ 0.85: not met), order with ≥ one outside 0.85 (≤ 0.60: not met), raw outside 27.0° vs 1.5 × inside 56.5° (not met).
- Alongside: L — does not explain (order both inside 0.50 (≥ 0.85: not met), order with ≥ one outside 0.91 (≤ 0.60: not met), raw outside 35.6° vs 1.5 × inside 39.7° (not met)); DL — does not explain (order both inside 0.45 (≥ 0.85: not met), order with ≥ one outside 0.86 (≤ 0.60: not met), raw outside 29.7° vs 1.5 × inside 53.3° (not met)).
- **The pattern is the reverse of the hypothesis for all three arms:** held-out sources inside the training range are ordered worse and (for D and DL) localised worse than those outside it. Pairs that are both inside are the closest pairs (median |Δθ| 44.5° against 59.2° with one outside and 116.8° with both outside), so order accuracy by pair type is confounded with angular separation; the coverage split cannot separate the two with six loudspeakers.
- **Gap, not inside/outside:** D 29.0° at a gap of 10–20° against 39.4° at 20–40°; L 29.0° at a gap of 10–20° against 30.0° at 20–40°; DL 29.9° at a gap of 10–20° against 37.4° at 20–40°; teacher on twin 19.4° at a gap of 10–20° against 32.8° at 20–40°. Error grows with the distance to the nearest training angle for D, DL and the teacher, but not for L; no RIR has a gap below 10° or above 40°, so only these two bins exist.
- **Teacher on the twin:** order both inside 0.95 (≥ 0.85: met), order with ≥ one outside 0.79 (≤ 0.60: not met), raw outside 36.7° vs 1.5 × inside 30.3° (met). The teacher orders both-inside pairs well (0.95) and does worse with a source outside; its raw error rises outside on A0 only. So the teacher does show a drop outside, while the adapted arms do not: the arms' failures are not the teacher's extrapolation pattern carried over.
- **B (descriptive):** only 1 fold(s) hold out a loudspeaker type absent from training (f6: S6+S7, omnidirectional, training sources all directional). D fails 2 of 2 such units and 2 of 10 units whose types are present; L fails 1 of 2 such units and 2 of 10 units whose types are present; DL fails 2 of 2 such units and 2 of 10 units whose types are present.
- **C (learning curve, fixed in advance): DATA-LIMITED.** mean within-mic r k=1 +0.35, k=2 +0.33, k=3 +0.59, k=4 +0.54; k=4 > k=1: yes; k=4 − k=2 = +0.21 (≥ 0.15: yes); |k=3 − k=2| = 0.26, |k=4 − k=2| = 0.21 (both ≤ 0.05: no).
- **D (loudspeaker type, fixed in advance): does NOT matter by the fixed rule.** f5: with 12.8° vs without 47.6° (difference +34.9°); f4: with 55.1° vs without 36.5° (difference -18.6°). Rule: in both folds the "with" run beats the "without" run on the omnidirectional held-out source by ≥ 10° raw.

## A. Error against the gap to the nearest training angle

![err_vs_gap.png](err_vs_gap.png)

Tables: `AB.md`.

## C. Learning curve (arm D, folds f1, f2, f5; k = 0 locked model, k = 4 distill-cv D at step 2 500)

18 of 18 runs evaluated. Subsets: `subsets.json`.

| n | n_units | mean_r | sd_r | share_correct | mean_raw | sd_raw | mean_coverage | mean_synth |
|---|---|---|---|---|---|---|---|---|
| 0 | 6 | 0.26 | 0.46 | 0.33 | 69.97 | 11.96 | 0.00 | 19.26 |
| 1 | 12 | 0.35 | 0.53 | 0.83 | 54.97 | 19.16 | 0.00 | 19.25 |
| 2 | 12 | 0.33 | 0.48 | 0.67 | 45.48 | 19.79 | 0.33 | 19.13 |
| 3 | 12 | 0.59 | 0.45 | 0.92 | 33.07 | 16.08 | 0.33 | 19.46 |
| 4 | 6 | 0.54 | 0.50 | 0.83 | 30.73 | 12.08 | 0.50 | 19.13 |


![learning_curve.png](learning_curve.png)

![r_vs_coverage.png](r_vs_coverage.png)

### Units

| name | n | unit | correct | order | r | raw | coverage | synth |
|---|---|---|---|---|---|---|---|---|
| locked-f1 | 0 | f1-A0 | no | 0.35 | 0.37 | 81.43 | 0.00 | 19.26 |
| locked-f1 | 0 | f1-A1 | yes | 0.53 | 0.53 | 60.44 | 0.00 | 19.26 |
| locked-f2 | 0 | f2-A0 | yes | 0.89 | 0.78 | 60.20 | 0.00 | 19.26 |
| locked-f2 | 0 | f2-A1 | no | 0.40 | 0.29 | 85.80 | 0.00 | 19.26 |
| locked-f5 | 0 | f5-A0 | no | 0.22 | -0.58 | 73.54 | 0.00 | 19.26 |
| locked-f5 | 0 | f5-A1 | no | 0.44 | 0.16 | 58.42 | 0.00 | 19.26 |
| lc-f1-n1-s1 | 1 | f1-A0 | yes | 0.78 | 0.69 | 50.46 | 0.00 | 19.10 |
| lc-f1-n1-s1 | 1 | f1-A1 | yes | 0.71 | 0.74 | 38.63 | 0.00 | 19.10 |
| lc-f1-n1-s2 | 1 | f1-A0 | yes | 0.76 | 0.63 | 79.53 | 0.00 | 19.00 |
| lc-f1-n1-s2 | 1 | f1-A1 | yes | 1.00 | 0.93 | 64.77 | 0.00 | 19.00 |
| lc-f2-n1-s1 | 1 | f2-A0 | yes | 1.00 | 0.89 | 40.79 | 0.00 | 18.99 |
| lc-f2-n1-s1 | 1 | f2-A1 | yes | 0.53 | -0.19 | 77.43 | 0.00 | 18.99 |
| lc-f2-n1-s2 | 1 | f2-A0 | yes | 0.69 | 0.25 | 49.11 | 0.00 | 19.24 |
| lc-f2-n1-s2 | 1 | f2-A1 | yes | 0.75 | 0.22 | 81.50 | 0.00 | 19.24 |
| lc-f5-n1-s1 | 1 | f5-A0 | yes | 0.78 | 0.32 | 70.28 | 0.00 | 19.86 |
| lc-f5-n1-s1 | 1 | f5-A1 | no | 0.07 | -0.78 | 34.45 | 0.00 | 19.86 |
| lc-f5-n1-s2 | 1 | f5-A0 | no | 0.40 | -0.25 | 25.01 | 0.00 | 19.33 |
| lc-f5-n1-s2 | 1 | f5-A1 | yes | 0.96 | 0.76 | 47.67 | 0.00 | 19.33 |
| lc-f1-n2-s1 | 2 | f1-A0 | yes | 0.87 | 0.74 | 45.83 | 0.00 | 19.38 |
| lc-f1-n2-s1 | 2 | f1-A1 | yes | 0.65 | 0.50 | 49.43 | 0.00 | 19.38 |
| lc-f1-n2-s2 | 2 | f1-A0 | yes | 0.51 | 0.38 | 73.70 | 0.00 | 19.08 |
| lc-f1-n2-s2 | 2 | f1-A1 | yes | 0.89 | 0.61 | 66.37 | 0.00 | 19.08 |
| lc-f2-n2-s1 | 2 | f2-A0 | yes | 1.00 | 0.93 | 19.67 | 0.50 | 19.43 |
| lc-f2-n2-s1 | 2 | f2-A1 | no | 0.38 | -0.02 | 47.60 | 0.50 | 19.43 |
| lc-f2-n2-s2 | 2 | f2-A0 | yes | 0.96 | 0.87 | 43.29 | 0.50 | 18.85 |
| lc-f2-n2-s2 | 2 | f2-A1 | yes | 0.64 | -0.10 | 80.94 | 0.50 | 18.85 |
| lc-f5-n2-s1 | 2 | f5-A0 | yes | 0.78 | 0.68 | 32.34 | 1.00 | 18.84 |
| lc-f5-n2-s1 | 2 | f5-A1 | no | 0.24 | 0.04 | 30.19 | 1.00 | 18.84 |
| lc-f5-n2-s2 | 2 | f5-A0 | no | 0.49 | -0.05 | 35.90 | 0.00 | 19.17 |
| lc-f5-n2-s2 | 2 | f5-A1 | no | 0.05 | -0.62 | 20.42 | 0.00 | 19.17 |
| lc-f1-n3-s1 | 3 | f1-A0 | yes | 1.00 | 0.93 | 32.70 | 0.00 | 19.23 |
| lc-f1-n3-s1 | 3 | f1-A1 | yes | 0.96 | 0.89 | 30.61 | 0.00 | 19.23 |
| lc-f1-n3-s2 | 3 | f1-A0 | yes | 1.00 | 0.82 | 34.59 | 0.00 | 19.57 |
| lc-f1-n3-s2 | 3 | f1-A1 | yes | 1.00 | 0.88 | 30.33 | 0.00 | 19.57 |
| lc-f2-n3-s1 | 3 | f2-A0 | yes | 1.00 | 0.93 | 40.71 | 0.50 | 19.63 |
| lc-f2-n3-s1 | 3 | f2-A1 | no | 0.47 | -0.14 | 77.06 | 0.50 | 19.63 |
| lc-f2-n3-s2 | 3 | f2-A0 | yes | 1.00 | 0.89 | 22.80 | 0.50 | 19.24 |
| lc-f2-n3-s2 | 3 | f2-A1 | yes | 0.69 | 0.14 | 43.12 | 0.50 | 19.24 |
| lc-f5-n3-s1 | 3 | f5-A0 | yes | 0.95 | 0.81 | 27.91 | 1.00 | 19.59 |
| lc-f5-n3-s1 | 3 | f5-A1 | yes | 0.85 | 0.42 | 18.36 | 1.00 | 19.59 |
| lc-f5-n3-s2 | 3 | f5-A0 | yes | 0.96 | 0.80 | 17.10 | 0.00 | 19.51 |
| lc-f5-n3-s2 | 3 | f5-A1 | yes | 0.53 | -0.30 | 21.61 | 0.00 | 19.51 |
| cv-f1-D@2500 | 4 | f1-A0 | yes | 1.00 | 0.86 | 29.99 | 0.00 | 19.15 |
| cv-f1-D@2500 | 4 | f1-A1 | yes | 1.00 | 0.92 | 23.79 | 0.00 | 19.15 |
| cv-f2-D@2500 | 4 | f2-A0 | yes | 1.00 | 0.87 | 27.37 | 0.50 | 18.40 |
| cv-f2-D@2500 | 4 | f2-A1 | no | 0.40 | -0.30 | 54.55 | 0.50 | 18.40 |
| cv-f5-D@2500 | 4 | f5-A0 | yes | 0.91 | 0.71 | 27.51 | 1.00 | 19.83 |
| cv-f5-D@2500 | 4 | f5-A1 | yes | 0.58 | 0.16 | 21.17 | 1.00 | 19.83 |


## D. Loudspeaker-type ablation (arm D, 3 training sources)

`omni_raw` / `omni_edge`: per-RIR median raw error and edge fraction (median ≤ 10° or ≥ 170°) on the omnidirectional held-out source alone (S7 for f5, S6 for f4), both arrays.

| name | train | omni_source | omni_raw | omni_edge | A0_correct | A0_order | A0_r | A0_raw | A1_correct | A1_order | A1_r | A1_raw | synth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spk-f5-with | S0,S1,S6 | S7 | 12.76 | 0.00 | yes | 0.80 | 0.72 | 32.02 | no | 0.38 | 0.36 | 29.74 | 19.60 |
| spk-f5-without | S0,S1,S2 | S7 | 47.63 | 0.00 | no | 0.24 | -0.35 | 60.75 | no | 0.35 | -0.35 | 20.77 | 20.09 |
| spk-f4-with | S0,S1,S7 | S6 | 55.15 | 0.00 | no | 0.24 | 0.25 | 44.17 | yes | 0.71 | -0.30 | 68.54 | 20.06 |
| spk-f4-without | S0,S1,S2 | S6 | 36.52 | 0.00 | no | 0.33 | -0.20 | 26.76 | yes | 0.53 | 0.24 | 43.98 | 20.56 |


## Commands

```
PY=/storage/reie/.venv_custom_ssh/bin/python
$PY scripts/distill/dl_ab.py                      # A and B -> AB.md, ab.json, err_vs_gap.png
$PY scripts/distill/dl_run.py subsets             # C/D subsets -> subsets.json (seed 2026)
$PY scripts/distill/dl_run.py queue --gpu 0 &     # one worker per GPU: train (train_distill.py --arm D
$PY scripts/distill/dl_run.py queue --gpu 1 &     #   --heldout, 2 500 steps), evaluate, W&B sync, push
$PY scripts/distill/dl_run.py tables              # interim.md, lc_*.csv, spk.csv, plots, W&B lc-summary
$PY scripts/distill/dl_report.py                  # this report
```

Runs: `/storage/reie/experiments/data-limit/{lc,spk}/<name>`. Commit at generation: `fb86970`.
