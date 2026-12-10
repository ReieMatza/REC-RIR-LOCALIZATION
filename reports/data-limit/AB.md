# Data-limit A and B: coverage and loudspeaker type (existing predictions, no GPU)

Written by the worker. Plan: `reports/data-limit/EXPERIMENTS_DATA_LIMIT.md`, sections A and B. Inputs: the distill-cv per-RIR predictions of D, L and DL at step 5 000 (held-out pair of each fold, A0 and A1, 20 clips per RIR) and the locked model on the twin (aligned pairs). Code: `scripts/distill/dl_ab.py`; numbers in `ab.json`.

## Readings

- **A (D, fixed in advance): coverage does NOT explain the failures.** order both inside 0.48 (≥ 0.85: not met), order with ≥ one outside 0.85 (≤ 0.60: not met), raw outside 27.0° vs 1.5 × inside 56.5° (not met).
- Alongside: L — does not explain (order both inside 0.50 (≥ 0.85: not met), order with ≥ one outside 0.91 (≤ 0.60: not met), raw outside 35.6° vs 1.5 × inside 39.7° (not met)); DL — does not explain (order both inside 0.45 (≥ 0.85: not met), order with ≥ one outside 0.86 (≤ 0.60: not met), raw outside 29.7° vs 1.5 × inside 53.3° (not met)).
- **The pattern is the reverse of the hypothesis for all three arms:** held-out sources inside the training range are ordered worse and (for D and DL) localised worse than those outside it. Pairs that are both inside are the closest pairs (median |Δθ| 44.5° against 59.2° with one outside and 116.8° with both outside), so order accuracy by pair type is confounded with angular separation; the coverage split cannot separate the two with six loudspeakers.
- **Gap, not inside/outside:** D 29.0° at a gap of 10–20° against 39.4° at 20–40°; L 29.0° at a gap of 10–20° against 30.0° at 20–40°; DL 29.9° at a gap of 10–20° against 37.4° at 20–40°; teacher on twin 19.4° at a gap of 10–20° against 32.8° at 20–40°. Error grows with the distance to the nearest training angle for D, DL and the teacher, but not for L; no RIR has a gap below 10° or above 40°, so only these two bins exist.
- **Teacher on the twin:** order both inside 0.95 (≥ 0.85: met), order with ≥ one outside 0.79 (≤ 0.60: not met), raw outside 36.7° vs 1.5 × inside 30.3° (met). The teacher orders both-inside pairs well (0.95) and does worse with a source outside; its raw error rises outside on A0 only. So the teacher does show a drop outside, while the adapted arms do not: the arms' failures are not the teacher's extrapolation pattern carried over.
- **B (descriptive):** only 1 fold(s) hold out a loudspeaker type absent from training (f6: S6+S7, omnidirectional, training sources all directional). D fails 2 of 2 such units and 2 of 10 units whose types are present; L fails 1 of 2 such units and 2 of 10 units whose types are present; DL fails 2 of 2 such units and 2 of 10 units whose types are present.

## A. Interpolation against extrapolation

Inside = the held-out true angle lies within [min, max] of the training sources' true angles at the same room configuration and microphone (all measured RIRs of the fold's four training sources, before the teacher filter); gap = distance to the nearest of them. Raw = mean over RIRs of |per-RIR median prediction − true angle|. Order accuracy per position of the held-out pair (|Δθ| ≥ 10°).

**pooled**

| model | share inside | raw inside ° | raw outside ° | raw gap 0–10° | raw gap 10–20° | raw gap 20–40° | raw gap > 40° | order: both inside | order: one outside | order: both outside | order: ≥ one outside | median |Δθ| of the pair ° (both in / one out / both out) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | 0.67 | 37.6 (n 880) | 27.0 (n 440) | – (0) | 29.0 (671) | 39.4 (649) | – (0) | 0.48 (330) | 0.77 (220) | 1.00 (110) | 0.85 (330) | 44.5 / 59.2 / 116.8 |
| L | 0.67 | 26.5 (n 880) | 35.6 (n 440) | – (0) | 29.0 (671) | 30.0 (649) | – (0) | 0.50 (330) | 0.87 (220) | 0.98 (110) | 0.91 (330) | 44.5 / 59.2 / 116.8 |
| DL | 0.67 | 35.5 (n 880) | 29.7 (n 440) | – (0) | 29.9 (671) | 37.4 (649) | – (0) | 0.45 (330) | 0.79 (220) | 1.00 (110) | 0.86 (330) | 44.5 / 59.2 / 116.8 |
| teacher on twin | 0.65 | 20.2 (n 784) | 36.7 (n 430) | – (0) | 19.4 (611) | 32.8 (603) | – (0) | 0.95 (256) | 0.72 (199) | 0.92 (105) | 0.79 (304) | 44.4 / 59.5 / 119.2 |

**A0**

| model | share inside | raw inside ° | raw outside ° | raw gap 0–10° | raw gap 10–20° | raw gap 20–40° | raw gap > 40° | order: both inside | order: one outside | order: both outside | order: ≥ one outside | median |Δθ| of the pair ° (both in / one out / both out) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | 0.67 | 32.7 (n 440) | 22.2 (n 220) | – (0) | 27.1 (451) | 33.8 (209) | – (0) | 0.62 (165) | 0.89 (110) | 1.00 (55) | 0.93 (165) | 44.2 / 54.3 / 109.4 |
| L | 0.67 | 23.0 (n 440) | 28.7 (n 220) | – (0) | 20.9 (451) | 33.5 (209) | – (0) | 0.67 (165) | 0.98 (110) | 1.00 (55) | 0.99 (165) | 44.2 / 54.3 / 109.4 |
| DL | 0.67 | 32.5 (n 440) | 23.0 (n 220) | – (0) | 26.5 (451) | 35.4 (209) | – (0) | 0.59 (165) | 0.94 (110) | 1.00 (55) | 0.96 (165) | 44.2 / 54.3 / 109.4 |
| teacher on twin | 0.65 | 19.8 (n 390) | 63.6 (n 210) | – (0) | 20.2 (405) | 66.2 (195) | – (0) | 0.95 (127) | 0.47 (93) | 0.92 (50) | 0.63 (143) | 44.2 / 58.1 / 109.4 |

**A1**

| model | share inside | raw inside ° | raw outside ° | raw gap 0–10° | raw gap 10–20° | raw gap 20–40° | raw gap > 40° | order: both inside | order: one outside | order: both outside | order: ≥ one outside | median |Δθ| of the pair ° (both in / one out / both out) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | 0.67 | 42.5 (n 440) | 31.9 (n 220) | – (0) | 32.9 (220) | 42.0 (440) | – (0) | 0.35 (165) | 0.65 (110) | 1.00 (55) | 0.76 (165) | 45.0 / 61.8 / 124.7 |
| L | 0.67 | 29.9 (n 440) | 42.6 (n 220) | – (0) | 45.6 (220) | 28.4 (440) | – (0) | 0.33 (165) | 0.76 (110) | 0.96 (55) | 0.83 (165) | 45.0 / 61.8 / 124.7 |
| DL | 0.67 | 38.5 (n 440) | 36.4 (n 220) | – (0) | 36.8 (220) | 38.3 (440) | – (0) | 0.31 (165) | 0.64 (110) | 1.00 (55) | 0.76 (165) | 45.0 / 61.8 / 124.7 |
| teacher on twin | 0.64 | 20.6 (n 394) | 11.1 (n 220) | – (0) | 17.9 (206) | 16.8 (408) | – (0) | 0.95 (129) | 0.94 (106) | 0.93 (55) | 0.94 (161) | 45.0 / 61.8 / 124.7 |

![err_vs_gap.png](err_vs_gap.png)

The teacher row uses the twin of the aligned pairs only (so its RIR counts are lower). No held-out RIR has a gap below 10° or above 40°: the six loudspeakers are spread so that every held-out angle is 10–40° from the nearest training angle.

## B. Loudspeaker type

Directional S0, S1, S2, S3; omnidirectional S6, S7 (S8 excluded).

| unit | held out | held-out types | training sources | training types | held-out types all in training | teacher correct | D: correct / r / raw ° | L: correct / r / raw ° | DL: correct / r / raw ° |
|---|---|---|---|---|---|---|---|---|---|
| f1-A0 | S0+S1 | dir + dir | S2,S3,S6,S7 | dir + omni | yes | yes | yes / 0.88 / 28.7 | yes / 0.86 / 41.2 | yes / 0.86 / 32.7 |
| f1-A1 | S0+S1 | dir + dir | S2,S3,S6,S7 | dir + omni | yes | yes | yes / 0.95 / 19.4 | yes / 0.87 / 40.1 | yes / 0.92 / 24.1 |
| f2-A0 | S0+S2 | dir + dir | S1,S3,S6,S7 | dir + omni | yes | yes | yes / 0.86 / 29.7 | yes / 0.97 / 17.6 | yes / 0.92 / 23.1 |
| f2-A1 | S0+S2 | dir + dir | S1,S3,S6,S7 | dir + omni | yes | yes | no / -0.51 / 62.6 | yes / -0.36 / 43.8 | no / -0.37 / 53.2 |
| f3-A0 | S1+S2 | dir + dir | S0,S3,S6,S7 | dir + omni | yes | no | yes / 0.61 / 25.1 | yes / 0.81 / 11.9 | yes / 0.61 / 19.9 |
| f3-A1 | S1+S2 | dir + dir | S0,S3,S6,S7 | dir + omni | yes | yes | yes / 0.95 / 34.3 | yes / 0.97 / 26.3 | yes / 0.92 / 37.1 |
| f4-A0 | S3+S6 | dir + omni | S0,S1,S2,S7 | dir + omni | yes | yes | yes / 0.54 / 27.4 | yes / 0.81 / 13.0 | yes / 0.63 / 20.7 |
| f4-A1 | S3+S6 | dir + omni | S0,S1,S2,S7 | dir + omni | yes | yes | no / -0.52 / 56.9 | no / -0.85 / 37.9 | no / -0.75 / 51.0 |
| f5-A0 | S3+S7 | dir + omni | S0,S1,S2,S6 | dir + omni | yes | yes | yes / 0.84 / 24.6 | yes / 0.95 / 21.3 | yes / 0.66 / 36.8 |
| f5-A1 | S3+S7 | dir + omni | S0,S1,S2,S6 | dir + omni | yes | yes | yes / 0.08 / 21.3 | no / -0.43 / 22.8 | yes / -0.26 / 24.2 |
| f6-A0 | S6+S7 | omni + omni | S0,S1,S2,S3 | dir | no | yes | no / -0.36 / 39.9 | no / -0.73 / 44.4 | no / -0.60 / 42.7 |
| f6-A1 | S6+S7 | omni + omni | S0,S1,S2,S3 | dir | no | yes | no / -0.04 / 39.5 | yes / 0.41 / 33.8 | no / 0.14 / 37.3 |

Raw = per-RIR median raw error (°). Twelve units only: descriptive, no test.
