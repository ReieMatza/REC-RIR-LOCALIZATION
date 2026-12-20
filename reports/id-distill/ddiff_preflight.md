# D-diff pre-flight (stage 8)

No D-diff result yet. Written and pushed, with the claim rules in `scripts/id_distill/ddiff.py`, before the first D-diff run.

## λ = 1

500-step run of fold 1, seed 2024, with the D-diff sampler and λ = 0 (L_diff logged, not trained): ratio = mean(real_emb) / mean(real_diff) over the logged rows of steps 0–500 (each the mean over the 50 steps before it) = 1.1359 / 0.8656 = **1.312**; nearest in {0.5, 1, 2, 4, 8} on a log scale: **1**.

## σ_Δ (`sigma_diff_HT.pt`)

Locked model on the HT twins of 2000 pairs of pairs drawn from the kept training pairs of all folds (seed 7, SNR U[5, 20] dB, training speech and noise). Per-dimension std of Δt over the 96 dimensions: min 0.043, median 0.396, max 1.221 (σ for L_emb, `sigma_HT.pt`: median 0.269).

## Step-0 checks (student = locked model; 50 pairs of pairs of fold 1, seed 2024 draws, SNR U[5, 20] dB)

- L_diff with the student on the twins: max 0.00e+00 (must be ≈ 0).
- L_diff with the student on the measured clips: mean 2.293, min 0.463, max 7.072 (must be > 0).
- After the 500 steps: 0 of 56 frozen tensors changed (none may); 467 trainable tensors changed.

## Pairs of pairs per fold

A = a training recording with at least one partner (same configuration, array and microphone, other source), drawn uniformly; B = one of its partners, drawn uniformly. Recordings without a partner are never drawn as A (they can't be drawn as B either, having no partner). Source combinations are counted per configuration × microphone.

| fold | held out | training recordings | without partner | positions with pairs | source combinations per position: min | median | max |
|---|---|---|---|---|---|---|---|
| 1 | S0 + S1 | 309 | 11 | 98 | 1 | 3.0 | 10 |
| 2 | S0 + S2 | 305 | 12 | 98 | 1 | 3.0 | 10 |
| 3 | S1 + S2 | 356 | 1 | 109 | 1 | 3.0 | 10 |
| 4 | S3 + S6 | 328 | 1 | 109 | 1 | 3.0 | 10 |
| 5 | S3 + S7 | 313 | 2 | 108 | 1 | 3.0 | 10 |
| 6 | S6 + S7 | 299 | 5 | 105 | 1 | 3.0 | 10 |

## Batches and weights

Micro-batches alternate: real (A and B, the student on the measured clips, the teacher on their HT twins) and synthetic (two clips of the locked corpus with the original losses). With 2-step accumulation each optimizer step sees 2 real and 2 synthetic clips. D sums one synthetic and one real clip per micro-batch and divides by the accumulation, so a step's gradient is mean(synthetic) + mean(real) over its clips. D-diff takes each micro-batch's loss as the mean over its two clips and does not divide by the accumulation, which gives the same mean(synthetic) + mean(real), plus λ · L_diff once per pair of pairs. Gradient clipping, fp16, AdamW, schedule, frozen parts and σ are D's (`train_distill.py` functions reused).

Pre-flight run: 3,212,256 trainable of 3,498,090 parameters (as D); at step 500 real_emb 0.787, real_diff 0.667, real_kl 0.818, synthetic 7.332; peak memory 16.5 GB; 82 s per 100 steps (sharing nothing; both GPUs otherwise idle).

## Claim rules

E-A to E-D as written in the plan, coded in `ddiff.claims`.
