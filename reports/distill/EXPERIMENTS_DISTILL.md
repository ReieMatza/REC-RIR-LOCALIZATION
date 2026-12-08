# Distillation pilot: teach the model to hear a measured response as its simulated twin

For the worker. Written 2026-12-08 by the planner, agreed with the author. Replaces the non-specular test as
task 1 of `HANDOFF_NEW_WORKER.md`.

## Idea

The locked model works on the simulated twin of a dEchorate response but collapses on the measured response.
The twin keeps only what a shoebox simulation produces (specular reflections); the measurement adds everything
else (scattering, device response, directivity, different reflection strengths). We train a copy of the model
(the **student**) so that, when it hears the **measured** version of a clip, its internal representation
matches what the frozen locked model (the **teacher**) produces when it hears the **twin** version of the same
clip. The localization heads stay frozen, so a successful student shows the heads on real data what they are
used to from simulation: the measurement is "cleaned" down to its specular content.

This is a proof of concept on the arrays the model was designed for (A0/A1, microphones near a wall). It tests
whether the cleaning generalizes to **new source positions** in rooms the student has heard. BUT and other
rooms come later, only if this works.

**Amended 2026-12-08 after the worker's pre-launch questions (`reports/distill/ANSWERS.md` on branch
`twin-adapt`). The body below is updated throughout; this note is a summary:** criterion 1 is now the within-microphone test (sign of
S7 − S3 correct at ≥ 75 % of microphone positions and within-microphone r ≥ 0.5; plain r(angle) is reported
but is not a gate, because the training-source constant already reaches 0.771); criterion 3 swaps metadata
between arrays within the same room configuration; reference 45.77° on all 220 RIRs; FiLM generators have 14
hidden units; D and L run in parallel on two GPUs; a pre-flight check computes the teacher's own
within-microphone values on the twin and stops if they are below 0.85 / 0.6.

## Fixed rules

1. The locked model is the teacher and the student's starting point; never modify the file:
   `/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar` (epoch 40), config
   `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`.
2. **Held-out sources S3 and S7 never appear in training**, in any form. **S8 is excluded entirely** (the
   teacher mirrors it on the twin, so it would teach a wrong target). Training sources: **S0, S1, S2, S6**.
3. Every arm trains for a **fixed length** and is judged on its **last checkpoint**. Intermediate checkpoints
   are evaluated and reported but are never used to choose a model, a learning rate or a stopping point.
4. Verdicts are fixed below; apply them as written.
5. Work on branch `twin-adapt`; code under `scripts/distill/`; report `reports/distill/report.md`; one line in
   `STATUS.md` per event. Push after every checkpoint evaluation (the author checks in along the way).

## Data

- **Pairs:** the twin-adapt pair files for A0/A1,
  `/storage/reie/data/twin-adapt-pairs/dechorate-arr01/twin/*.npz` (`rir` = measured, `rir_target` = twin
  aligned on the measured direct peak and scaled to the same direct-peak value; 685 pairs passed the 2 ms
  alignment check). Use `index.csv` to select sources.
  - Training: sources S0, S1, S2, S6 (report the number of pairs).
  - Held-out test: S3, S7 (report the number of pairs).
- **Metadata:** the pair file's room parameters (rotated frame), identical for teacher and student.
- **Clip construction for a pair** (training): one speech crop from the locked corpus's training speech list,
  one noise segment from its training noise list, SNR drawn from U[5, 20] dB.
  - Teacher input: speech ∗ `rir_target` + noise. Student input: speech ∗ `rir` + noise.
  - Same speech crop, same noise segment, **same noise gain** for both (set relative to the direct-path speech
    of the measured response; the two direct peaks are equal after alignment).
  - Each input is then normalised exactly as the existing loader normalises its input.
  - Implement as a new dataset mode for pair files that returns both inputs, the metadata and the labels.
- **Synthetic replay:** half of every batch comes from the locked corpus training set with its usual targets
  and losses (reconstruction and localization), so the student does not forget simulation.

## Model and what trains

- **Teacher:** the locked model, frozen, `eval()` mode, no gradients, FiLM applied with the metadata.
- **Student:** a copy of the locked model. The **angle and distance heads are frozen** in every arm. FiLM is
  always applied with the real metadata.
- **Trainable in D and L:** everything except the two heads and the FiLM generators (encoder, noise and speech
  branches, CTF trunk, decoders, localization embedding layers).
- **Trainable in D-film:** as D, **plus** the existing FiLM generators, **plus** new FiLM sites in the early
  backbone: after the encoder and after every layer of the noise branch (2) and the speech branch (6). New
  generators have the same form as the existing ones (MLP, one 14-unit hidden layer) and are initialised to
  identity (last layer zero, so γ = 1, β = 0): at step 0 D-film must give **exactly** the locked model's
  outputs (check on 20 clips, max |difference| < 1e-5). The all-zero-metadata bypass must keep working.

## Losses on the real pairs

Let ℓ be logits, z the localization embedding (the vector the heads read), H the output of the last CTF trunk
layer (channels × frequency × frames); subscript t = teacher on the twin input, s = student on the measured
input.

- **Posterior distillation**, angle and distance summed, temperature τ = 2:
  L_KL = τ² · KL( softmax(ℓ_t / τ) ‖ softmax(ℓ_s / τ) ).
- **Embedding matching**, each dimension standardised by the teacher's statistics:
  L_emb = mean_d ((z_s,d − z_t,d) / σ_d)².
- **Trunk matching** (the "cleaning" of the full representation), per channel standardised:
  L_trunk = mean_{c,f,t} |H_s − H_t| / σ_c.
- σ_d and σ_c: standard deviations of the teacher's z and H (per channel, over frequency and frames) on twin
  inputs of the **training** pairs, from 2000 clips, computed once before training and saved. Use σ + 1e-6.
- **D and D-film:** L = L_KL + L_emb + L_trunk on the real half of the batch (weights 1).
- **L (control):** the original localization losses (Gaussian-smoothed cross-entropy, as in training) with
  the **true** angle and distance of the training pairs, on the student's measured input; no teacher. This
  answers whether distillation adds anything over plain fine-tuning on the true labels.
- Synthetic half (all arms): the original reconstruction and localization losses, weights as in the locked
  config.
- Log every term separately.

## Training (each arm)

AdamW, lr 1e-4 with cosine decay to 1e-6, **20 000 optimizer steps**, effective batch 4 (per-GPU 2 with
2-step accumulation, as in the twin-adapt pilot), 50 % synthetic / 50 % real pairs, seed 2024, gradient
clipping as in the locked config. Checkpoint every 2 500 steps (8 checkpoints plus step 0).
**Order:** D on GPU 0 and L on GPU 1 in parallel, then D-film; the free GPU then goes to the queue (task 3,
then task 4). The arms are independent and seeded.

Stop an arm early only if the loss becomes NaN, or the synthetic guard (below) is more than 5° worse than the
locked model at two consecutive checkpoints; report it as failed.

## Evaluation (every checkpoint, including step 0)

dEchorate protocol (20 clips per RIR, SNR 20 dB, seed 42, speech `config/reie_validation_speech_quick.txt`,
noise `config/reie_train_noise.txt`), no fine-tuning beyond the arm itself.

1. **Held-out sources S3 + S7, measured, A0/A1** (the decisive test): raw angle MAE (clip-level and per-RIR
   median), folded angle MAE, distance MAE, edge fraction, correlation of predicted with true angle and with
   true distance; per source; per array. Also:
   - the **within-microphone statistics** of criterion 1 (sign of d, within-microphone r; definitions in the
     verdict section);
   - **metadata swapped between arrays** within the same room configuration (A0_Mk ↔ A1_M(k+5)), the
     permutation of criterion 3;
   - the old next-`group_key` permutation (`eval_but.py --film_mode shuffle`), labelled "continuity with the
     pilot, not a gate".
   Evaluate on all 220 measured RIRs of S3 + S7 and also on the 191 aligned pairs.
2. **References on the same RIRs:**
   - **training-source constant:** per room configuration and microphone, the median of the true angles (and
     distances) of the training sources **S0, S1, S2, S6**, applied to S3 and S7: **45.77° / 0.812 m** on all
     220 RIRs, 45.46° / 0.782 m on the 191 aligned pairs (the earlier 43.16° included S8; report it too);
   - oracle constant (median of the held-out labels themselves), labelled "oracle, not a gate";
   - locked model (step 0); the twin-adapt pilot (P-twin 56.1°, P-meas 44.6°); the twin ceiling (locked model
     on the twin of S3 + S7: 20.4°).
3. **Student on the twin** of S3 + S7: the student must still work on clean inputs.
4. **Training sources S0, S1, S2, S6, measured, A0/A1:** the same metrics, to show how much is memorised.
5. **Distillation gap on held-out pairs:** L_KL, L_emb, L_trunk between the student on measured and the teacher
   on twin, for S3 + S7 (reported only).
6. **Synthetic guard:** fixed 1000-RIR subset of the synthetic test set, standard protocol (SNR U[5, 20] dB,
   held-out C2 speech and noise lists); locked model on the same subset next to it. For the last checkpoint of
   each arm also the full test set (n = 5000).

After each checkpoint evaluation: one line in `STATUS.md` (arm, step; held-out raw, edge fraction, sign
accuracy of d, within-microphone r, raw with metadata swapped between arrays; synthetic guard) and push.

## Pre-flight checks (before launching any arm)

1. **Polarity / teacher on the stored twin.** The locked model on `rir_target` and on the original `exact` twin,
   for the same 191 S3 + S7 pairs: raw angle MAE must agree within 1°. Otherwise report and wait.
2. **Teacher ceiling for criterion 1.** For the locked model on `rir_target` (191 pairs), compute the sign
   accuracy of d and the within-microphone r (definitions below; per-RIR medians). If the sign accuracy is below 0.85 or the
   within-microphone r below 0.6, the thresholds of criterion 1 are not reachable: report the values and wait.
3. D-film identity at step 0 (20 clips, max |difference| < 1e-5).
4. σ_d and σ_c from 2000 twin clips of the training pairs, saved.

## Verdict per arm (last checkpoint, fixed in advance)

Definitions, on held-out S3 + S7, measured, A0/A1, using every microphone position (room configuration ×
microphone) where both S3 and S7 have a prediction:
- **d** = median predicted angle of S7 − median predicted angle of S3 at that position. The true d is positive
  everywhere (+20.5° on A0, +25.7° on A1). d ≤ 0 counts as wrong.
- **within-microphone r** = correlation, over RIRs, between the **per-RIR median** predicted angle and the true
  angle, after subtracting at each position the mean of its RIRs' median predictions and the mean of their true
  angles. (Clip-level version reported too, not a gate.)

Criteria (on all 220 measured RIRs unless stated):
1. **sign of d correct at ≥ 75 % of microphone positions, and within-microphone r ≥ 0.5.**
   (Plain r(angle) is reported but is not a gate: the training-source constant already reaches 0.771.)
2. raw angle MAE below the training-source constant (**45.77°**), and edge fraction ≤ 0.25;
3. **metadata swapped between arrays** within the same room configuration at least 10° worse (raw) than correct
   metadata;
4. synthetic guard at most 2° above the locked model on the same subset;
5. for D and D-film only: raw angle MAE at least 5° lower than arm L.

**Pass:** all that apply. **Partial:** criterion 1 or 2 met but not all. **Fail:** otherwise.

## Report

`reports/distill/report.md`: verdict line per arm at the top; one table per arm over all checkpoints
(evaluations 1, 3, 4, 5, 6); the final comparison table (D, D-film, L, references); per-source table for the
last checkpoints; loss curves (every term) as images; the step-0 identity check for D-film; exact commands and
commit hash. Per-RIR prediction CSVs under `/storage/reie/experiments/distill/`.

Stop after the report. No further training without the author's go-ahead.
