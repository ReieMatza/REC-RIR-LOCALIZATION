# TG: training-pair gap check

Plan: `EXPERIMENTS_POSITIONS.md`, amendment 2026-12-25. Evaluation only; reading coded in `scripts/positions/tg.py` before any result.

## Reading: FLOOR

E1 arm D, six folds pooled: **R = 0.949** (training-pair L_trunk 0.506 / held-out 0.533); limits: floor ≥ 0.85, generalization gap ≤ 0.60. Trunk gap removed: 16.8 % on the training pairs, 15.8 % on the held-out pairs.

Descriptive R: D-clean 0.938 (6 folds), K-more (G1) 0.957 (6 folds), k = 3 0.928 (6 folds).

Checkpoints: step 5 000, seed 2024; the zero-shot is the locked model. Protocol of the held-out cleaning gap: 4 clips per pair, SNR 20 dB, seed 42, validation speech, training noise; student on the measured clip against the locked model on the HT twin. Zero-shot and trained values use the same clips. Forward passes in fp16 autocast, as in training (the stored held-out values are fp32). Pooled = clip-weighted. The code reproduces the stored fold-1 held-out gaps of E1 D and the locked model within 0.092 %. **K-more on its G2 training pairs is still to come** (descriptive; it runs after K, to keep K's delay to about an hour).

## Pooled

| checkpoint | fold | clips | L_trunk train | held-out | zero-shot, train pairs | zero-shot, held-out | R | removed, train (%) | removed, held-out (%) |
|---|---|---|---|---|---|---|---|---|---|
| E1 D | pooled (6) | 7640 | 0.506 | 0.533 | 0.608 | 0.633 | 0.949 | 16.8 | 15.8 |
| D-clean | pooled (6) | 7640 | 0.451 | 0.480 | 0.608 | 0.633 | 0.938 | 25.9 | 24.1 |
| K-more (G1) | pooled (6) | 7640 | 0.507 | 0.530 | 0.608 | 0.633 | 0.957 | 16.5 | 16.2 |
| k = 3 | pooled (6) | 4708 | 0.498 | 0.536 | 0.601 | 0.633 | 0.928 | 17.2 | 15.3 |

| checkpoint | fold | L_emb train | L_emb held-out | L_emb zero-shot, train pairs | L_emb zero-shot, held-out | L_KL train | L_KL held-out | L_KL zero-shot, train pairs | L_KL zero-shot, held-out |
|---|---|---|---|---|---|---|---|---|---|
| E1 D | pooled (6) | 0.357 | 0.907 | 7.706 | 8.586 | 0.238 | 1.849 | 5.667 | 7.231 |
| D-clean | pooled (6) | 2.859 | 3.438 | 7.706 | 8.586 | 1.922 | 3.499 | 5.667 | 7.231 |
| K-more (G1) | pooled (6) | 0.449 | 0.855 | 7.706 | 8.586 | 0.372 | 1.839 | 5.667 | 7.231 |
| k = 3 | pooled (6) | 0.307 | 0.997 | 7.884 | 8.586 | 0.190 | 2.508 | 5.767 | 7.231 |

## Per fold: trunk

| checkpoint | fold | clips | L_trunk train | held-out | zero-shot, train pairs | zero-shot, held-out | R | removed, train (%) | removed, held-out (%) |
|---|---|---|---|---|---|---|---|---|---|
| E1 D | 1 | 1236 | 0.532 | 0.475 | 0.653 | 0.552 | 1.121 | 18.5 | 14.0 |
| D-clean | 1 | 1236 | 0.474 | 0.432 | 0.653 | 0.552 | 1.097 | 27.3 | 21.7 |
| K-more (G1) | 1 | 1236 | 0.534 | 0.469 | 0.653 | 0.552 | 1.139 | 18.2 | 15.1 |
| k = 3 | 1 | 928 | 0.541 | 0.485 | 0.673 | 0.552 | 1.117 | 19.5 | 12.2 |
| E1 D | 2 | 1220 | 0.514 | 0.514 | 0.627 | 0.604 | 0.999 | 18.1 | 14.9 |
| D-clean | 2 | 1220 | 0.456 | 0.465 | 0.627 | 0.604 | 0.981 | 27.3 | 23.1 |
| K-more (G1) | 2 | 1220 | 0.517 | 0.517 | 0.627 | 0.604 | 1.001 | 17.5 | 14.5 |
| k = 3 | 2 | 544 | 0.483 | 0.511 | 0.584 | 0.604 | 0.945 | 17.3 | 15.4 |
| E1 D | 3 | 1424 | 0.521 | 0.527 | 0.628 | 0.624 | 0.989 | 16.9 | 15.5 |
| D-clean | 3 | 1424 | 0.464 | 0.472 | 0.628 | 0.624 | 0.983 | 26.0 | 24.3 |
| K-more (G1) | 3 | 1424 | 0.520 | 0.523 | 0.628 | 0.624 | 0.994 | 17.2 | 16.2 |
| k = 3 | 3 | 864 | 0.491 | 0.525 | 0.593 | 0.624 | 0.935 | 17.1 | 15.8 |
| E1 D | 4 | 1312 | 0.488 | 0.571 | 0.580 | 0.688 | 0.854 | 15.9 | 17.1 |
| D-clean | 4 | 1312 | 0.434 | 0.513 | 0.580 | 0.688 | 0.846 | 25.1 | 25.4 |
| K-more (G1) | 4 | 1312 | 0.490 | 0.572 | 0.580 | 0.688 | 0.856 | 15.6 | 16.9 |
| k = 3 | 4 | 868 | 0.467 | 0.579 | 0.551 | 0.688 | 0.807 | 15.2 | 15.9 |
| E1 D | 5 | 1252 | 0.485 | 0.572 | 0.574 | 0.691 | 0.848 | 15.5 | 17.2 |
| D-clean | 5 | 1252 | 0.432 | 0.516 | 0.574 | 0.691 | 0.837 | 24.8 | 25.3 |
| K-more (G1) | 5 | 1252 | 0.485 | 0.571 | 0.574 | 0.691 | 0.850 | 15.5 | 17.3 |
| k = 3 | 5 | 616 | 0.507 | 0.566 | 0.627 | 0.691 | 0.896 | 19.0 | 18.1 |
| E1 D | 6 | 1196 | 0.494 | 0.553 | 0.583 | 0.657 | 0.892 | 15.2 | 15.8 |
| D-clean | 6 | 1196 | 0.441 | 0.496 | 0.583 | 0.657 | 0.890 | 24.2 | 24.5 |
| K-more (G1) | 6 | 1196 | 0.497 | 0.542 | 0.583 | 0.657 | 0.917 | 14.7 | 17.5 |
| k = 3 | 6 | 888 | 0.492 | 0.567 | 0.578 | 0.657 | 0.867 | 14.9 | 13.7 |

## Per fold: embedding and output

| checkpoint | fold | L_emb train | L_emb held-out | L_emb zero-shot, train pairs | L_emb zero-shot, held-out | L_KL train | L_KL held-out | L_KL zero-shot, train pairs | L_KL zero-shot, held-out |
|---|---|---|---|---|---|---|---|---|---|
| E1 D | 1 | 0.364 | 1.216 | 7.880 | 8.489 | 0.228 | 2.001 | 6.829 | 5.386 |
| D-clean | 1 | 2.978 | 3.515 | 7.880 | 8.489 | 1.757 | 2.678 | 6.829 | 5.386 |
| K-more (G1) | 1 | 0.439 | 0.933 | 7.880 | 8.489 | 0.350 | 1.669 | 6.829 | 5.386 |
| k = 3 | 1 | 0.339 | 1.105 | 7.499 | 8.489 | 0.188 | 2.488 | 6.296 | 5.386 |
| E1 D | 2 | 0.360 | 0.815 | 7.154 | 9.265 | 0.241 | 1.707 | 5.391 | 7.760 |
| D-clean | 2 | 2.814 | 3.529 | 7.154 | 9.265 | 1.725 | 3.529 | 5.391 | 7.760 |
| K-more (G1) | 2 | 0.440 | 0.800 | 7.154 | 9.265 | 0.352 | 1.786 | 5.391 | 7.760 |
| k = 3 | 2 | 0.291 | 0.805 | 8.446 | 9.265 | 0.181 | 1.573 | 7.500 | 7.760 |
| E1 D | 3 | 0.361 | 0.901 | 7.397 | 10.190 | 0.232 | 1.796 | 5.597 | 8.892 |
| D-clean | 3 | 2.988 | 3.786 | 7.397 | 10.190 | 1.883 | 4.259 | 5.597 | 8.892 |
| K-more (G1) | 3 | 0.442 | 0.914 | 7.397 | 10.190 | 0.357 | 1.861 | 5.597 | 8.892 |
| k = 3 | 3 | 0.288 | 1.327 | 6.521 | 10.190 | 0.199 | 4.274 | 4.249 | 8.892 |
| E1 D | 4 | 0.348 | 0.824 | 7.380 | 8.916 | 0.249 | 1.865 | 4.804 | 8.801 |
| D-clean | 4 | 2.758 | 3.637 | 7.380 | 8.916 | 2.005 | 3.980 | 4.804 | 8.801 |
| K-more (G1) | 4 | 0.463 | 0.885 | 7.380 | 8.916 | 0.425 | 2.242 | 4.804 | 8.801 |
| k = 3 | 4 | 0.297 | 0.942 | 8.499 | 8.916 | 0.179 | 2.189 | 5.107 | 8.801 |
| E1 D | 5 | 0.352 | 0.749 | 7.783 | 8.213 | 0.231 | 1.635 | 4.745 | 8.575 |
| D-clean | 5 | 2.750 | 3.098 | 7.783 | 8.213 | 2.026 | 3.654 | 4.745 | 8.575 |
| K-more (G1) | 5 | 0.452 | 0.790 | 7.783 | 8.213 | 0.378 | 1.831 | 4.745 | 8.575 |
| k = 3 | 5 | 0.308 | 0.769 | 7.876 | 8.213 | 0.183 | 1.485 | 5.897 | 8.575 |
| E1 D | 6 | 0.359 | 0.898 | 8.737 | 6.051 | 0.246 | 2.110 | 6.743 | 3.829 |
| D-clean | 6 | 2.852 | 2.986 | 8.737 | 6.051 | 2.143 | 2.913 | 6.743 | 3.829 |
| K-more (G1) | 6 | 0.456 | 0.795 | 8.737 | 6.051 | 0.367 | 1.680 | 6.743 | 3.829 |
| k = 3 | 6 | 0.312 | 1.006 | 8.672 | 6.051 | 0.204 | 3.014 | 6.183 | 3.829 |

Per-clip values: `/storage/reie/experiments/id-distill/tg/`. Code: `scripts/positions/tg.py verify run report`.
