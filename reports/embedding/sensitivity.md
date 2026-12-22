# Head sharpness and sensitivity checks

Plan: `reports/embedding/EXPERIMENTS_HEAD_SENSITIVITY.md`. Evaluation only; code `scripts/embedding/sensitivity.py`.

## Readings (each must hold for both head seeds)

- **Over-confident, C-3:** does not hold. Twin angle entropy (τ = 1): s2024 4.400, s2025 4.331 nats vs locked 4.568 (limit ≤ 3.426).
- **Over-confident, C-4c:** does not hold. Twin angle entropy (τ = 1): s2024 4.239, s2025 4.241 nats vs locked 4.568 (limit ≤ 3.426).
- **Frozen-fit brittleness, C-3:** **holds**. KL under the E1 D residual: s2024 1.531, s2025 2.037 vs locked 0.981 (limit ≥ 1.471).
- **Frozen-fit brittleness, C-4c:** **holds**. KL under the E1 D residual: s2024 4.519, s2025 3.554 vs locked 0.981 (limit ≥ 1.471).
- **Attention brittleness:** **holds**. KL under the E1 D residual, C-4c / C-3: s2024 4.519 / 1.531 (× 2.95), s2025 3.554 / 2.037 (× 1.75); limit × 1.5.

**Direction:** attention brittleness → drop 4c for distillation; only end-to-end integration remains.

Applied as written: of the table's rows, only "attention brittleness" matches, because the row "frozen-fit brittleness, not attention brittleness" excludes the case where attention brittleness also holds. Note for the review: frozen-fit brittleness also holds for **C-3**, which has no attention (KL under the E1 D residual 1.56× and 2.08× the locked head's, seeds 2024 and 2025), so refitting today's design on frozen features already makes it more sensitive to the real residual; the residual is large (‖Δ‖ / ‖x_twin‖ ≈ 0.81–0.87) and structured (the random control of the same norm moves every head far less).

## S1. Sharpness

Cached H0 features: dEchorate HT twins (685 RIRs × 20 clips, clamped metadata, SNR 20 dB, seed 42) and the standard synthetic test (5 000 clips). Entropy in nats; MAE: synthetic class-level, twins against the raw labels.

| set | head | angle entropy τ=1 | angle max p τ=1 | angle entropy τ=2 | angle max p τ=2 | distance entropy | distance max p | angle MAE (°) |
|---|---|---|---|---|---|---|---|---|
| dech_twin | locked | 4.568 | 0.020 | 4.880 | 0.013 | 2.287 | 0.169 | 32.15 |
| dech_twin | 3_s2024 | 4.400 | 0.023 | 4.724 | 0.015 | 2.224 | 0.181 | 26.10 |
| dech_twin | 3_s2025 | 4.331 | 0.024 | 4.669 | 0.016 | 2.226 | 0.179 | 23.01 |
| dech_twin | 4c_s2024 | 4.239 | 0.026 | 4.609 | 0.018 | 2.195 | 0.184 | 21.66 |
| dech_twin | 4c_s2025 | 4.241 | 0.026 | 4.609 | 0.018 | 2.180 | 0.188 | 23.52 |
| test | locked | 4.294 | 0.025 | 4.649 | 0.017 | 2.257 | 0.174 | 19.56 |
| test | 3_s2024 | 4.121 | 0.029 | 4.484 | 0.020 | 2.218 | 0.181 | 16.57 |
| test | 3_s2025 | 4.063 | 0.030 | 4.422 | 0.021 | 2.209 | 0.182 | 16.19 |
| test | 4c_s2024 | 3.995 | 0.032 | 4.344 | 0.023 | 2.166 | 0.189 | 14.90 |
| test | 4c_s2025 | 4.016 | 0.031 | 4.369 | 0.022 | 2.168 | 0.189 | 15.11 |

## S2. Sensitivity to the real residual (folds 1–4, seed 2024 students; pooled)

Δ = student x_CTF on the measured held-out clip − locked x_CTF on the HT twin of the same RIR, same speech, noise and SNR (E1 test protocol). The teacher's features were recomputed live on a held-out HT-twin tree listing the same RIRs in the same order (rows matched by RIR and clip index; the cached H0 twins come from an all-RIR run with other clip draws). KL = τ² · KL at τ = 2 (the E1 L_KL definition), angle output. Δangle = mean |argmax change| (°). r = within-microphone r of head(x_twin + Δ), per-RIR medians, mean over the 8 units; correct out of 8.

Scale ‖Δ‖ / ‖x_twin‖ (median over clips): E1 D 0.869, C-3 0.812, C-4c 0.845. The random control has the norm of the E1 D residual.

| head | residual | KL | Δangle (°) | r | units correct |
|---|---|---|---|---|---|
| locked | E1 D | 0.981 | 46.3 | +0.50 | 6/8 |
| locked | C-3 | 1.338 | 54.1 | +0.46 | 6/8 |
| locked | C-4c | 2.120 | 62.6 | +0.38 | 5/8 |
| locked | random (E1 D norm) | 0.038 | 5.8 | +0.59 | 7/8 |
| 3_s2024 | E1 D | 1.531 | 36.7 | +0.32 | 7/8 |
| 3_s2024 | C-3 | 1.493 | 45.1 | +0.11 | 4/8 |
| 3_s2024 | C-4c | 2.975 | 59.0 | +0.28 | 7/8 |
| 3_s2024 | random (E1 D norm) | 0.609 | 19.9 | +0.51 | 7/8 |
| 3_s2025 | E1 D | 2.037 | 41.3 | +0.18 | 5/8 |
| 3_s2025 | C-3 | 2.053 | 51.0 | +0.17 | 3/8 |
| 3_s2025 | C-4c | 3.531 | 63.8 | +0.31 | 5/8 |
| 3_s2025 | random (E1 D norm) | 0.804 | 19.0 | +0.75 | 8/8 |
| 4c_s2024 | E1 D | 4.519 | 47.3 | -0.11 | 2/8 |
| 4c_s2024 | C-3 | 3.853 | 56.1 | -0.01 | 5/8 |
| 4c_s2024 | C-4c | 4.954 | 58.6 | +0.03 | 5/8 |
| 4c_s2024 | random (E1 D norm) | 0.780 | 18.2 | +0.54 | 6/8 |
| 4c_s2025 | E1 D | 3.554 | 41.9 | -0.19 | 3/8 |
| 4c_s2025 | C-3 | 3.102 | 51.4 | -0.09 | 4/8 |
| 4c_s2025 | C-4c | 4.200 | 62.5 | +0.18 | 6/8 |
| 4c_s2025 | random (E1 D norm) | 0.857 | 19.6 | +0.33 | 5/8 |

Per fold: `/storage/reie/experiments/embedding/sensitivity/s2_per_fold.csv`.
