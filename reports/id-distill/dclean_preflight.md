# D-clean pre-flight (stage 6)

No result yet. Written and pushed before the first D-clean run.

## λ = 8

From the E1 arm-D logs (seed 2024, all six folds; the logged rows of steps 50–500, each the mean over the 50 optimizer steps before it, so steps 0–500): ratio = mean(real_kl + real_emb + real_trunk) / mean(real_trunk), pooled over the folds = **5.80**. On a log scale it is nearest to 8 in {1, 2, 4, 8} (|log2 5.80 − log2 4| = 0.54, |log2 5.80 − log2 8| = 0.46).

| fold | logged rows | real_kl | real_emb | real_trunk | ratio |
|---|---|---|---|---|---|
| 1 | 10 | 1.344 | 1.041 | 0.566 | 5.21 |
| 2 | 10 | 1.350 | 1.044 | 0.542 | 5.42 |
| 3 | 10 | 1.507 | 1.122 | 0.550 | 5.78 |
| 4 | 10 | 1.382 | 1.075 | 0.513 | 5.79 |
| 5 | 10 | 1.473 | 1.167 | 0.504 | 6.24 |
| 6 | 10 | 1.584 | 1.224 | 0.515 | 6.46 |

## Step 0 (student = locked model), 20 training pairs of fold 1 (seed 2024 draws, SNR U[5, 20] dB, training speech and noise)

- L_trunk, student on the measured clip vs teacher on the HT twin: **0.6017** (must be > 0).
- L_trunk, both on the HT twin: **0.00e+00** (must be ≈ 0).

## What trains

- D: 3,212,256 trainable parameters (467 tensors), 285,834 frozen (56 tensors).
- D-clean: 3,128,735 trainable (457 tensors), 369,355 frozen (66 tensors).
- Newly frozen in D-clean (10 tensors): `embedding_1dconv.bn1.bias`, `embedding_1dconv.bn1.weight`, `embedding_1dconv.conv1.bias`, `embedding_1dconv.conv1.weight`, `embedding_1dconv.conv2.bias`, `embedding_1dconv.conv2.weight`, `weight_layer.0.bias`, `weight_layer.0.weight`, `weight_layer.2.bias`, `weight_layer.2.weight`.
- Reading: `weight_layer` (the attention pooling over frames right after `ctf_layers[-1]`) is on the localization path between the trunk and `angle_fc1`, so it is frozen. It also feeds `decoder_CTF`; `decoder_CTF`, `decoder_spch` and `decoder_rev` (synthetic reconstruction losses only) train as in D. `film_conditioner` and the `film_embedding_conv*` generators were already frozen in D.
- `train_distill.py` asserts that no tensor downstream of `ctf_layers[-1]` on the localization path, and no FiLM generator, is trainable.

## Gradient check (one real micro-batch of 2, loss λ · L_trunk)

- Gradient reaches the encoder: |grad| sum 2.316e+01; last trunk layer 8.894e+01.
- Frozen tensors with a gradient: 0 (all frozen tensors have no gradient).
- Trainable modules that get no gradient from the real loss (they train on the synthetic clip only): decoder_CTF, decoder_rev, decoder_spch.

## 50-step smoke test (fold 1, seed 2024, λ = 8; micro-batch 2 × 2 accumulation = effective batch 4)

- Peak memory 16.2 GB, 83 s for 50 steps including start-up (RTX 6000 Ada, sharing GPU 0 with a running stage 4b run).
- Step 50: real_trunk 0.560, real_total 4.480 (= λ · real_trunk), monitored real_emb 6.381, mon_kl 6.487; synthetic total 7.217; all finite.
- run_info: trainable 3,128,735 of 3,498,090 parameters, lambda_trunk 8.0.

## Claim rules

Coded in `scripts/id_distill/dclean.py` (`claims`), pushed with this file, before any D-clean result.
