# R6 (10-fold version): dEchorate source holdout, heads-only few-shot

**Verdict: few-shot fine-tuning on held-out sources does NOT generalize.** Pooled raw error 65.2° (zero-shot 78.8°) is above the training-source constant (50.8°) and above the oracle per-position constant (29.2°); within-microphone order is reversed (pair order accuracy 0.20, 0/10 folds > 0.5; mean within-mic r -0.61), and shuffling the metadata changes little (67.0°).

Two runs carry the name R6. This is the completed **10-fold** run (`/storage/reie/experiments/r6-dechorate-source-holdout-s2033`, two sources held out per fold, A0+A1). The planner's R6 is twin-adapt phase 3 (one source held out per fold, 7 folds); folds 0-1 of that run are done and folds 2-6 are queued after data-limit. Its report will be `reports/round2/R6.md`.

## Setup

- Locked model (`free-mic-z-h100-miczfree-s2033/ckpt/best.tar`), heads only, 8 epochs, lr 1e-4, 8 training clips per RIR, 20 evaluation clips per RIR, no synthetic mixing (from the run's `summary.txt`).
- Each fold trains on all RIRs of the 5 remaining sources (all rooms, both arrays) and tests on the 2 held-out sources.
- References (from `aggregate_r6.py`): **training-source constant** = per room×microphone, the MAE-minimizing angle of the training sources' labels (the reference a model must beat); **oracle per-position constant** = the same fitted on the held-out labels themselves (oracle: it sees the test labels); oracle one constant = one angle for all.
- Order metrics (added here, as in distill-big/cv): per-RIR median predictions; pair order accuracy over pairs of held-out sources at the same position with |Δθ| ≥ 10°; within-microphone r centred per position. A fold is "correct" if its order accuracy > 0.5.
- Pooled MAE: mean over all held-out RIRs of all folds (each RIR is held out in 2-3 folds). `summary.txt` pools clip-level and gives 78.93 / 64.87 / 67.07°; the RIR-level pooling here differs by < 1°.

## Pooled

| | n RIRs | raw ° | folded ° | distance m | pair order | folds > 0.5 | mean within-mic r | pooled within-mic r |
|---|---|---|---|---|---|---|---|---|
| **all sources** | | | | | | | | |
| Zero-shot (locked) | 2134 | 78.8 | 40.8 | 1.014 | 0.56 | 7/10 | +0.12 | +0.57 |
| Fine-tuned | 2134 | 65.2 | 38.8 | 0.771 | 0.20 | 0/10 | -0.61 | -0.73 |
| Fine-tuned, shuffled metadata | 2134 | 67.0 | 33.5 | 0.882 | 0.30 | 1/10 | -0.34 | -0.28 |
| Training-source constant | 2134 | 50.8 | 35.0 | 1.228 | – | – | – | – |
| Oracle per-position constant (oracle) | 2134 | 29.2 | 18.8 | 0.686 | – | – | – | – |
| Oracle one constant (oracle) | 2134 | 33.2 | 24.4 | 0.742 | – | – | – | – |
| **without S8** | | | | | | | | |
| Zero-shot (locked) | 1870 | 69.2 | 45.4 | 1.027 | 0.61 | 6/10 | +0.34 | – |
| Fine-tuned | 1870 | 63.1 | 35.2 | 0.616 | 0.20 | 0/10 | -0.63 | – |
| Fine-tuned, shuffled metadata | 1870 | 64.1 | 29.7 | 0.759 | 0.27 | 1/10 | -0.40 | – |
| Training-source constant | 1870 | 47.9 | 29.8 | 1.073 | – | – | – | – |
| Oracle per-position constant (oracle) | 1870 | 24.1 | 16.2 | 0.752 | – | – | – | – |
| Oracle one constant (oracle) | 1870 | 24.6 | 19.5 | 0.597 | – | – | – | – |

## Per fold (all held-out sources)

| fold | held out | train / test RIRs | zero raw | FT raw | shuffle raw | train-const raw | oracle raw | zero folded | FT folded | FT dist | FT order | FT r | zero order | zero r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | S2,S3 | 528 / 220 | 76.4 | 51.7 | 53.1 | 32.5 | 12.0 | 66.3 | 44.3 | 0.843 | 0.17 | -0.42 | 0.69 | 0.57 |
| 1 | S2,S8 | 550 / 198 | 106.5 | 48.6 | 62.8 | 45.0 | 34.0 | 40.0 | 39.9 | 0.870 | 0.28 | -0.19 | 0.43 | -0.49 |
| 2 | S0,S2 | 528 / 220 | 71.4 | 55.8 | 62.3 | 41.1 | 31.5 | 50.1 | 35.9 | 0.431 | 0.07 | -0.74 | 0.64 | 0.57 |
| 3 | S1,S3 | 528 / 220 | 74.7 | 59.9 | 57.3 | 53.8 | 38.9 | 41.4 | 27.8 | 0.506 | 0.27 | -0.68 | 0.56 | 0.41 |
| 4 | S0,S7 | 528 / 220 | 61.6 | 77.1 | 80.2 | 64.5 | 8.0 | 38.3 | 38.3 | 1.038 | 0.49 | -0.29 | 0.69 | 0.40 |
| 5 | S6,S8 | 550 / 198 | 96.3 | 73.1 | 72.6 | 56.5 | 36.9 | 24.2 | 44.7 | 1.093 | 0.19 | -0.74 | 0.10 | -0.79 |
| 6 | S1,S8 | 550 / 198 | 106.5 | 88.8 | 82.7 | 75.0 | 42.0 | 13.8 | 55.2 | 1.320 | 0.10 | -0.77 | 0.69 | 0.15 |
| 7 | S1,S2 | 528 / 220 | 74.8 | 70.4 | 61.9 | 64.8 | 27.0 | 42.3 | 40.1 | 0.505 | 0.24 | -0.53 | 0.31 | -0.10 |
| 8 | S3,S6 | 528 / 220 | 65.7 | 48.5 | 57.6 | 35.8 | 22.3 | 51.6 | 25.7 | 0.500 | 0.13 | -0.85 | 0.65 | 0.29 |
| 9 | S0,S6 | 528 / 220 | 61.2 | 79.7 | 80.8 | 41.8 | 41.8 | 35.3 | 38.5 | 0.697 | 0.00 | -0.88 | 0.74 | 0.23 |

## Per fold without S8 (folds that hold out S8 keep only the other source)

| fold | held out | n RIRs | zero raw | FT raw | shuffle raw | train-const raw | oracle raw | FT order | FT r |
|---|---|---|---|---|---|---|---|---|---|
| 0 | S2,S3 | 220 | 76.4 | 51.7 | 53.1 | 32.5 | 12.0 | 0.17 | -0.42 |
| 1 | S2,S8 | 110 | 74.2 | 33.7 | 42.2 | 23.9 | 18.3 | – | – |
| 2 | S0,S2 | 220 | 71.4 | 55.8 | 62.3 | 41.1 | 31.5 | 0.07 | -0.74 |
| 3 | S1,S3 | 220 | 74.7 | 59.9 | 57.3 | 53.8 | 38.9 | 0.27 | -0.68 |
| 4 | S0,S7 | 220 | 61.6 | 77.1 | 80.2 | 64.5 | 8.0 | 0.49 | -0.29 |
| 5 | S6,S8 | 110 | 55.8 | 63.5 | 59.6 | 44.6 | 12.4 | – | – |
| 6 | S1,S8 | 110 | 74.2 | 89.3 | 80.5 | 77.8 | 16.3 | – | – |
| 7 | S1,S2 | 220 | 74.8 | 70.4 | 61.9 | 64.8 | 27.0 | 0.24 | -0.53 |
| 8 | S3,S6 | 220 | 65.7 | 48.5 | 57.6 | 35.8 | 22.3 | 0.13 | -0.85 |
| 9 | S0,S6 | 220 | 61.2 | 79.7 | 80.8 | 41.8 | 41.8 | 0.00 | -0.88 |

## Observations (computed)

- Fine-tuned raw error is below the training-source constant in 0/10 folds and below zero-shot in 8/10.
- Fine-tuning collapses the spread of predictions (per-fold prediction SD 8.6-37.9° vs 23-59° zero-shot in `summary.txt`) and reverses the within-microphone order: pair order accuracy falls from 0.56 zero-shot (7/10 folds > 0.5) to 0.20 (0/10). The shuffled-metadata model is about as good in raw error (pooled 67.0° vs 65.2°).
- The pooled training-source constant is itself far from the oracle per-position constant (50.8° vs 29.2°): the training sources' labels at a position are a poor guide to the held-out sources' angles there.
- The oracle constants here come from `aggregate_r6.py` (per-RIR, per room×microphone). `summary.txt` reports an oracle per-group constant of 36.89° computed by the training script; the two use different pooling and this report uses the former throughout.

## Reproduce

```
/storage/reie/.venv_custom_ssh/bin/python scripts/round2/r6_10fold_report.py
```

Inputs: `/storage/reie/experiments/r6-dechorate-source-holdout-s2033/r6_per_fold_metrics.csv` (from `aggregate_r6.py` in the same folder) and every fold's `preds_*.csv`. Commit at generation: `44ed249`.
