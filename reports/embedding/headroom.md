# Embedding headroom test: does a better embedding stage localize better?

Plan: `reports/embedding/EXPERIMENTS_EMBEDDING_HEADROOM.md`. Heads trained from scratch on the cached locked-model x_CTF; the locked model is unchanged.

## Reading: **MODEST**

- 4\* = **4c** (best validation metric of 4a, 4b, 4c at seed 2024: 4a 17.495, 4b 17.882, 4c 17.131).
- Δ = test angle MAE of 3 − 4\*: seed 2024 +1.663°, seed 2025 +1.090°; mean **+1.377°** (bottleneck ≥ 3° and better in both seeds; modest 1–3°; no headroom < 1°).
- Distance: 4\* − 3 = -0.0125 m (2024), -0.0105 m (2025) (not flagged; flag if > 0.03 m worse).
- Control 3 against the locked model: 16.567° vs 19.557° (-2.990°) — **more than 2° apart; the cache setup differs from the locked training**.
- What today's convolutions add (seed 2024, test angle): 1 − 3 = +6.256°, 2 − 3 = +4.425° (positive: 3 is better).

Cache check: the locked embedding stage and heads on the cached test features give 19.557° / 0.2581 m (reference 19.557° / 0.258 m; pass); on the dEchorate measured cache, 100/100 angle classes and 100/100 distance classes of the first 100 clips equal the direct forward pass (13700/13700 over all clips; angle MAE difference +0.000°; pass).

## All heads

Test at the validation-selected epoch (class-level locked metric). dEchorate zero-shot, descriptive: 685 ID RIRs × 20 clips, clamped metadata, SNR 20 dB, seed 42; measured and HT twin; gap = measured − twin raw error.

| head | seed | embedding params | selected epoch | val metric | test angle (°) | test distance (m) | test folded (°) | dEchorate measured raw (°) | folded | distance (m) | edge | within-mic r | order acc | HT twin raw (°) | twin r | gap measured − twin (°) | gap A0 | gap A1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4a | 2024 | 306,641 | 21 | 17.495 | 15.435 | 0.2256 | 8.187 | 80.4 | 40.0 | 0.89 | 0.723 | -0.07 | 0.46 | 27.9 | +0.52 | +52.5 | +47.7 | +57.0 |
| 4b | 2024 | 381,138 | 18 | 17.882 | 15.561 | 0.2157 | 8.514 | 80.7 | 39.4 | 0.93 | 0.683 | -0.10 | 0.47 | 22.4 | +0.74 | +58.3 | +48.8 | +67.0 |
| 4c | 2024 | 254,817 | 29 | 17.131 | 14.904 | 0.2110 | 8.119 | 67.4 | 34.6 | 1.23 | 0.377 | -0.14 | 0.45 | 21.7 | +0.73 | +45.8 | +35.0 | +55.7 |
| 3 | 2024 | 80,096 | 15 | 18.466 | 16.567 | 0.2235 | 9.000 | 79.6 | 38.9 | 0.98 | 0.651 | -0.07 | 0.46 | 26.1 | +0.47 | +53.5 | +53.6 | +53.4 |
| 2 | 2024 | 0 | 30 | 24.528 | 20.991 | 0.2581 | 12.482 | 76.3 | 36.2 | 1.19 | 0.626 | -0.04 | 0.45 | 34.0 | +0.35 | +42.3 | +45.7 | +39.2 |
| 1 | 2024 | 0 | 25 | 26.530 | 22.823 | 0.2672 | 13.621 | 80.8 | 37.3 | 1.16 | 0.667 | -0.02 | 0.46 | 40.6 | +0.12 | +40.2 | +43.4 | +37.2 |
| 4c | 2025 | 254,817 | 22 | 17.617 | 15.106 | 0.2094 | 8.187 | 73.6 | 33.7 | 1.09 | 0.542 | -0.07 | 0.49 | 23.5 | +0.64 | +50.1 | +40.1 | +59.4 |
| 3 | 2025 | 80,096 | 23 | 18.263 | 16.197 | 0.2198 | 8.858 | 76.0 | 38.4 | 0.96 | 0.701 | -0.03 | 0.46 | 23.0 | +0.60 | +53.0 | +46.6 | +58.9 |

## Per array (dEchorate)

| head | seed | array | measured raw | measured r | order | twin raw | twin r | gap |
|---|---|---|---|---|---|---|---|---|
| 1 | 2024 | A0 | 82.2 | -0.06 | 0.44 | 38.8 | +0.04 | +43.4 |
| 1 | 2024 | A1 | 79.5 | +0.02 | 0.48 | 42.3 | +0.17 | +37.2 |
| 2 | 2024 | A0 | 77.4 | -0.15 | 0.41 | 31.7 | +0.27 | +45.7 |
| 2 | 2024 | A1 | 75.3 | +0.05 | 0.49 | 36.1 | +0.40 | +39.2 |
| 3 | 2024 | A0 | 79.4 | -0.13 | 0.43 | 25.8 | +0.46 | +53.6 |
| 3 | 2024 | A1 | 79.8 | -0.03 | 0.48 | 26.4 | +0.47 | +53.4 |
| 3 | 2025 | A0 | 73.2 | -0.04 | 0.46 | 26.5 | +0.47 | +46.6 |
| 3 | 2025 | A1 | 78.6 | -0.02 | 0.45 | 19.7 | +0.67 | +58.9 |
| 4a | 2024 | A0 | 78.5 | -0.12 | 0.43 | 30.8 | +0.35 | +47.7 |
| 4a | 2024 | A1 | 82.2 | -0.03 | 0.48 | 25.1 | +0.61 | +57.0 |
| 4b | 2024 | A0 | 76.7 | -0.06 | 0.46 | 27.9 | +0.46 | +48.8 |
| 4b | 2024 | A1 | 84.4 | -0.13 | 0.48 | 17.3 | +0.89 | +67.0 |
| 4c | 2024 | A0 | 65.3 | -0.21 | 0.40 | 30.3 | +0.29 | +35.0 |
| 4c | 2024 | A1 | 69.4 | -0.09 | 0.49 | 13.6 | +0.97 | +55.7 |
| 4c | 2025 | A0 | 71.0 | -0.18 | 0.46 | 30.9 | +0.27 | +40.1 |
| 4c | 2025 | A1 | 76.0 | +0.01 | 0.52 | 16.6 | +0.84 | +59.4 |

## Runs and commands

- `scripts/embedding/cache.py {test,val,train_s11,train_s12,dech_meas,dech_twin,check}`; `scripts/embedding/heads.py train --variant V --seed S`; `heads.py final`.
- W&B project `rec-rir-localization`, group `embedding`: h1-1-s2024, h1-2-s2024, h1-3-s2024, h1-3-s2025, h1-4a-s2024, h1-4b-s2024, h1-4c-s2024, h1-4c-s2025.
