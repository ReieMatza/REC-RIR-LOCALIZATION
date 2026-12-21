# Embedding headroom test: does a better embedding stage localize better?

For the worker. Written 2026-12-21 by the planner, agreed with the author. Evaluation of new heads on cached
features only: **the locked model is not changed, and nothing here retrains the backbone.**

## Why

The embedding stage turns the pooled trunk output (`x_CTF`, 257 frequencies × 96 channels) into the 96-number
vector the heads read. The pooling over time comes from the original Rec-RIR. Everything after it (the
convolutions over frequency, the max pool, FiLM) was added for localization and has never been compared with an
alternative. Two weaknesses are visible in `model/RecRIR.py`:
- **Narrow view.** The two convolutions see about 7 frequency bins (≈ 220 Hz at 31.25 Hz per bin). A reflection
  delayed by τ produces peaks and notches every 1/τ Hz, spread over the whole band, so the stage cannot measure
  that spacing.
- **Position lost.** The global max pool over frequency discards where a feature occurs.

This test asks, cheaply, whether a stage that sees the whole band does better. Readings are fixed below. Only a
clear win justifies the expensive next step: putting the new stage into the full model and retraining.

## Fixed rules

1. Never modify the locked model (`/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar`,
   config `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`) or any data tree in place.
2. The designs of all variants and every hyperparameter are fixed in this plan. No variant is changed after a
   result is seen. Every variant that runs is reported.
3. Model selection (best epoch, best version of design 4) uses the **validation** set only. The test set is
   evaluated once per head, at its selected epoch.
4. Code under `scripts/embedding/`; reports under `reports/embedding/`; features under
   `/storage/reie/experiments/embedding/cache/`. W&B project `rec-rir-localization`, group `embedding`.
5. Small text and image files only in git; no feature caches or checkpoints.

## Stage H0: the feature cache

The locked model's forward pass with `return_embedding=True` returns `x_CTF` ([B, 257, 1, 96]), the input of the
embedding stage. Cache it in fp16, together with the 7 room-metadata entries the model receives, and the angle and
distance labels (the classes the locked model trains on, and the raw values).

| Set | RIRs | Clips | Speech, noise, SNR | Seed |
|---|---|---|---|---|
| **train** | the locked corpus training list | **2 per RIR** (two independent speech/noise/SNR/crop draws) | as the locked trainer: training lists, SNR U[5, 20] dB, 4 s | 11 and 12 |
| **validation** | the locked corpus validation list | 1 per RIR | as the locked trainer's validation | 13 |
| **test** | the standard protocol: the same 5 000 clips as the 19.557° reference (`scripts/round2/r8_same_clips.py` loader: test RIR list, C2 lists, SNR U[5, 20] dB, 4 s, seed 2024) | 1 per RIR | as stated | 2024 |
| **dEchorate measured** | the 685 ID RIRs (A0/A1), **clamped metadata** (amendment B1 of `EXPERIMENTS_ID_DISTILL.md`) | 20 per RIR | E1 protocol: SNR 20 dB, `reie_validation_speech_quick.txt`, `reie_train_noise.txt` | 42 |
| **dEchorate HT twins** | the HT twins of the same RIRs, clamped metadata | 20 per RIR | same as measured | 42 |

**Cache check (must pass before stage H1).** Apply the locked model's own embedding stage and heads to the cached
test features. The angle and distance errors must match the locked model's standard-protocol result (19.557°,
0.258 m) to within 0.05° and 0.002 m (fp16 rounding). Do the same on 100 dEchorate measured clips against a direct
forward pass. If either check fails, write BLOCKED with the numbers and stop.

Report the cache sizes and the time taken in `reports/embedding/H0_cache.md`.

## Stage H1: the heads

### Common to every variant

- **Input:** cached `x_CTF` (257 × 96) and the 7 metadata entries.
- **After the embedding (all variants):** the locked architecture exactly, trained **from scratch**:
  - FiLM on the embedding (`film_conditioner`);
  - angle head 96 → 512 → 256 → 181, ReLU, FiLM after each hidden layer, the locked dropout;
  - distance head: FiLM, then 96 → 53.
  - FiLM generators: 7 → 14 → 2 × width, identity initialisation (`film_identity_init = true`), as locked.
  - For variant 2, the embedding is 192-dimensional and the heads take 192, as in the code's `"variance"` option.
- **Losses:** as the locked config. Angle cross-entropy with Gaussian label smoothing σ = 10 (classes), distance
  cross-entropy with σ = 2, weights 1. No reconstruction losses (the backbone is not in the graph).
- **Optimiser:** AdamW, lr 5e-4, weight decay as the locked config, cosine decay to 1e-6 over **30 epochs** of the
  cached training set, batch 256, gradient clipping 1.0.
- **Selection:** after each epoch, evaluate the validation set. Select the epoch with the best locked metric:
  angle MAE + 10 × distance MAE.
- **Training seed:** 2024 for every variant (initialisation and batch order).
- **Report per head:** parameter count of the embedding stage, validation curve, selected epoch, test angle MAE,
  test distance MAE, mirror-folded angle error, and the dEchorate numbers below.

### The variants (fixed now)

**4a. Dilated convolutions + attention pooling over frequency.**
- Add a learned frequency-position embedding (257 × 96) to the input.
- 7 residual blocks, dilations 1, 2, 4, 8, 16, 32, 64. Each block: LayerNorm over channels → Conv1d over
  frequency (kernel 3, dilation d, padding d, 96 → 96) → GELU → Conv1d 1 × 1 (96 → 96) → FiLM from the metadata
  (identity init) → add the block's input. Receptive field 255 bins.
- Attention pooling over frequency: LayerNorm → Linear(96 → 1) → softmax over the 257 bins → weighted sum →
  96-dimensional embedding.

**4b. 4a plus a delay view.**
- Branch 1: 4a as above (96-dim).
- Branch 2: for each channel, an orthonormal DCT-II of `x_CTF` across the 257 bins (fixed, not learned). Keep the
  absolute values of coefficients 1–128 (128 × 96). Then two Conv1d layers over that axis (kernel 3, 96 → 96,
  GELU), LayerNorm, attention pooling over the 128 coefficients → 96-dim.
- Concatenate both branches (192) → Linear(192 → 96) → embedding.

**4c. Transformer over frequency.**
- Add a learned frequency-position embedding (257 × 96).
- 2 pre-norm Transformer encoder layers: d_model 96, 4 heads, feed-forward 384, dropout 0.1, GELU. Apply FiLM
  from the metadata (identity init) after each layer.
- Final LayerNorm, attention pooling over frequency as in 4a → 96-dim.

**3. Current design (control).** `Embedding1DConv` exactly as in `model/RecRIR.py`: Conv1d k = 5 → ReLU →
BatchNorm → FiLM → Conv1d k = 3, stride 2 → ReLU → FiLM → global max pool. Trained from scratch like the others.

**2. Mean + std over frequency** (the code's `"variance"` option), 192-dim.

**1. Mean over frequency** (the code's `"mean"` option), 96-dim.

### Order

1. H0 (cache and its check).
2. **4a, 4b, 4c** (two in parallel, one per GPU).
3. **3** (control).
4. **2, 1**.
5. **Confirmation:** the best version of 4, chosen by **validation** metric (call it 4\*), and the control 3
   again with training seed **2025**.

Update `reports/embedding/H1_interim.md` after every head.

## Readings (fixed in advance)

Let Δ = test angle MAE of 3 − test angle MAE of 4\*, averaged over seeds 2024 and 2025.

- **Bottleneck:** Δ ≥ 3°, and 4\* is better than 3 in both seeds. Integrating the new stage into the full model is
  worth the cost.
- **Modest:** 1° ≤ Δ < 3°. The planner and the author decide.
- **No headroom:** Δ < 1°. The limit is upstream of the embedding stage; leave it as it is.

Also, without changing the reading:
- **Distance:** flag it if 4\* is more than 0.03 m worse than 3 on test distance MAE.
- **Cache setup:** if the control 3 differs from the locked model (19.557°) by more than 2°, say so prominently.
  The comparison is still 4\* against 3, on the same cache.
- **What the design adds:** report 3 − 1 and 3 − 2, i.e. how much today's convolutions add over simple pooling.

**Descriptive, no verdict: dEchorate zero-shot.** For every head (selected epoch), on the cached measured and HT
twin features: raw and folded angle error, distance error, edge fraction, within-microphone r and order accuracy
(per-RIR medians, as in E1), pooled and per array. Also the **twin-to-measured gap** (measured − twin raw error),
to see whether a design is more robust to measured recordings.

## Report

`reports/embedding/headroom.md`, with at the top:
- the reading;
- Δ per seed;
- a table of all heads: parameters, selected epoch, validation metric, test angle and distance MAE, folded error,
  and the dEchorate measured, twin and gap numbers.

Then a STATUS line.
