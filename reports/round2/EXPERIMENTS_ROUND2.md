# Experiments for the paper — round 2 (follow-ups)

Second list for the agent with access to the training cluster and the code repo
(`ReieMatza/REC-RIR-LOCALIZATION`). Round 1 (`docs/experiments-todo.md`, items A1–A8, B1, B4, C1, C2, D1) is
complete. This list contains only what the review of those results showed is still missing.
Written 2026-11-21.

## Status at a glance

| Item | What | Cost | Priority |
|---|---|---|---|
| R1 | dEchorate: stronger controls for the fine-tuning tables | labels only, no GPU | 1 |
| R2 | dEchorate: what do the predictions look like before fine-tuning? | existing CSVs + a few RIRs, no training | 1 |
| R3 | Does our corpus carry a timing or level cue? | read the loader, no run | 1 |
| R4 | One evaluation protocol for every synthetic table | evaluation only | 2 |
| R5 | Validate the Neri implementation on `synthetic_both` | small training (5 folds) | 2 |
| R6 | dEchorate: source holdout, ten folds | heads-only fine-tuning | 2 |
| R7 | Lineage of the locked model (for the backbone table) | look up, no run | 2 |
| R8 | Neri baselines on our corpus: same protocol, full training set | evaluation, then optional training | 3 |
| R9 | Backbone table: pretrained start, localization losses only | one long training run | 3, only on the author's go-ahead |
| R10 | Twin with the real wall pattern | RIR generation + evaluation | 3, only on the author's go-ahead |

Do them in this order. R1–R3 need no GPU and decide how the real-data and baseline sections are written,
so report them as soon as they are done; do not wait for the rest.

## Ground rules

- **Locked model, unchanged:** `/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar`
  (epoch 40, seed 2024), config `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`,
  corpus `…-w09-miczfree-s2033` (100k / 5k / 5k). Second seed: `…/s2033-seed2025/ckpt/best.tar` (epoch 46).
  No retraining of the locked model in this round.
- **Standard synthetic protocol from now on:** full test set, n = 5000, SNR U[5, 20] dB, with the held-out lists
  `config/reie_test_speech_heldout_c2.txt` and `config/reie_test_noise_heldout_c2.txt`.
  Reference on this protocol: **19.557° / 0.258 m** (seed 2024), 19.170° / 0.246 m (seed 2025),
  chance 44.753° / 1.987 m.
- Report angle (degrees) and distance (metres) separately. For every number give checkpoint, config, split,
  number of clips or RIRs, SNR, seed.
- Where there are several draws, folds or seeds, give each one plus mean and standard deviation.
- **Mirror-folded angle error** = min(|pred − θ|, |pred − (180° − θ)|). For reference, a uniformly random
  prediction against a uniform true angle gives about 45° raw and about 30° folded.
- No invented or carried-over numbers. If something cannot be completed, say so and why.
- Do not start B2 or B3. Do not start R9 or R10 without an explicit go-ahead.

## Why this round exists (one paragraph per finding)

- **Real data.** Before fine-tuning the locked model carries no angle information on measured dEchorate
  (76–80°, correlation between predicted and true angle −0.04), while the simulated twin is fine
  (19.5° without S8 and S1). After heads-only fine-tuning it beats the best per-microphone constant only when
  microphones are held out (23.6° against 38.0° at 80 %). With an array held out it is worse than the constant
  (48.4° against 37.9°), and with microphones and sources held out much worse (59.0° against 35.4°).
  Held-out microphones sit centimetres from training microphones in the same array and face the same sources, so
  the per-microphone constant is too weak a control for that table. The ten-fold source holdout was replaced by a
  three-draw pilot, and no table has a constant baseline for distance.
- **Baselines.** The Neri network scores 1.36 m on our corpus. The authors' own follow-up (IWAENC 2026,
  arXiv:2605.07694; `papers/rir-analysis/README.md` in their repo) reports **1.29 m (95 % interval 1.17–1.41)**
  for the same network once the timing and level cues are removed (`synthetic_both`); the 0.11 m of the TASLP
  paper assumed a known propagation delay and a fixed source level. Our number is therefore plausible, but the
  implementation has only been checked against the 0.11 m setting (0.171 m obtained), and we have not confirmed
  that our corpus really lacks both cues.
- **Protocol.** The headline, the ablations (A3), the metadata tables (A4, A4-a) and the breakdowns (A5) use two
  different speech / noise lists and two different clip sets. The paper needs one.
- **Backbone table.** The from-scratch model (A8, 31.56° / 0.486 m) is compared with a locked model that started
  from a pretrained checkpoint, so the table shows the value of the pretrained backbone, not of the
  reconstruction losses.

---

## R1. dEchorate: stronger controls for the fine-tuning tables (labels only, no GPU)

Use the existing A6 folds and prediction CSVs
(`experiments/a6-dechorate-tables-s2033/`, `a6-dechorate-micfrac-s2033-gpu{0,1}/`, `a6-dechorate-array-s2033/`,
`a6-dechorate-micsrc-s2033/`). Nothing is retrained.

1. **Nearest-training-microphone baseline.** For every held-out RIR (room configuration, source, microphone),
   find the nearest *training* microphone (Euclidean distance between the rotated microphone positions) that has
   an RIR for the same room configuration and the same source, and use that RIR's true angle and true distance
   as the prediction. Compute it for every mic-fraction fold (20 / 40 / 60 / 80 %, three draws each) and for the
   two array-holdout folds (the nearest training microphone is then in the other array). It is not defined for
   the mic × source folds, where the source is unseen; say so in the table.
   Report angle MAE, mirror-folded angle MAE and distance MAE, with and without S8, per draw and pooled.
2. **Constant baselines for distance.** For every row of every A6 table: the MAE-minimising constant distance
   per room-configuration × microphone group (the same grouping as the angle "oracle group"), and the global
   constant. With and without S8.
3. **Constants fitted on training labels only.** The existing "oracle group" is fitted on the held-out labels.
   Add the same constant fitted on the *training* labels of each fold (per array, since held-out microphones have
   no training labels of their own), for angle and distance.
4. **Fill the gaps in A6.** The before-fine-tuning mirror-folded and with / without-S8 columns are missing for
   mic fractions 60 % and 20 %, array fold A1, and mic × source draws 1 and 2, because `preds_zero_*.csv` were
   not rewritten on resume. Regenerate those predictions (evaluation only) and complete the columns.
5. **One table per split**, same columns everywhere:
   before fine-tuning / after fine-tuning / after with permuted metadata / nearest training microphone /
   constant from training labels / best constant on held-out labels — each as raw angle, folded angle, distance;
   then the same without S8. Per draw and pooled mean ± std.

State in one line per split whether fine-tuning beats the nearest-training-microphone baseline.

## R2. dEchorate: what do the predictions look like before fine-tuning? (no training)

B4 ruled out a label or coordinate convention error. It did not describe *how* the model fails. Use the B4
per-RIR CSVs (`/storage/reie/experiments/b4-above-chance-diagnosis/measured/scatter_rir_median.csv` and
`twin-exact/scatter_rir_median.csv`).

1. **Distribution of predictions.** Histogram (10° bins) of predicted angle, measured and twin, next to the
   histogram of true angle. Do the measured predictions collapse onto a narrow range? Same for distance
   (0.25 m bins).
2. **Per room configuration** (11 rows): RT60 used in the metadata, whether it is inside the training range
   (0.2–1.5 s), number of RIRs, raw and folded angle MAE, distance MAE, correlation between predicted and true
   angle and between predicted and true distance — measured and twin side by side.
3. **Per source × array** (14 cells): true angle range, mean predicted angle, raw and folded MAE, measured and
   twin. Sources S2 and S3 have a folded error of about 65° on measured data, which is far above the roughly 30°
   of a random prediction, so their predictions are systematically biased; show where they land.
4. **Signal-level audit of the measured RIRs** against their twins, for ten RIRs spread over sources and room
   configurations (include one each of S2, S3, S8): sampling rate and resampling path; whether and how the RIR
   is trimmed, aligned or normalised before convolution; arrival time of the direct path against distance / c;
   direct-to-reverberant ratio; energy decay curve and the RT60 estimated from it against the metadata RT60;
   polarity of the direct path. Report one table and say in words whether anything in the preparation of the
   measured RIRs differs from what the synthetic generator produces.
5. **Out-of-range metadata.** Room height is 2.355 m (training minimum 2.5 m) for every RIR and RT60 is below
   0.2 s for seven of the eleven configurations. Re-evaluate measured and twin with the room height entry clamped
   to 2.5 m (and z_m/L_z recomputed), and separately with RT60 clamped to 0.2 s. Evaluation only. Report raw and
   folded angle and distance.

End with a short verdict: do the measured predictions collapse, are they biased per source, or are they noisy;
and did the audit find any difference in how measured RIRs enter the pipeline.

## R3. Does our corpus carry a timing or level cue? (read the code, no run)

Needed to state in the paper that our setting corresponds to the Neri authors' uncalibrated one.
Read `dataset/dataset_RecRIR.py` (and whatever it calls) and report, with file and line references:

1. **Timing.** Is the clip start aligned to the start of the utterance or to the RIR's direct path, or is it a
   random crop of a longer reverberant signal? Is the propagation delay of the RIR preserved, removed or
   randomised?
2. **Level.** Is the reverberant speech, the mixture or the source normalised per clip (peak, RMS, other)? After
   the loader, does the received level still depend on source distance? Check empirically as well: correlation
   between clip RMS and true distance over 1000 test clips.
3. The same two questions for the copy of the loader used in `neri_on_our_corpus.py`, if it differs.

## R4. One evaluation protocol for every synthetic table (evaluation only)

Re-run the following on the standard protocol (full test, n = 5000, SNR U[5, 20] dB, held-out lists). A4-a and
A4-c are already on it and need no re-run.

1. **A3 rows:** normal; metadata zeroed; metadata permuted; audio → silence; audio → noise; audio permuted;
   the audio-only network (raw and mirror-folded angle, distance); the metadata-only MLP.
2. **A8 model** (`a8-no-rir-reconstruction-miczfree-s2033/ckpt/best.tar`): angle and distance.
3. **A4 remaining pieces:** the noise perturbation (factor U[0.9, 1.1] on one entry at a time), the mirror test
   (x ← 1 − x: fraction within 5° of 180° − θ̂, median change in angle and in distance) and angle MAE in five bins
   of |x_m/L_x − 0.5|.
4. **A5 breakdowns:** by SNR (5 / 10 / 15 / 20 dB), RT60, room size √(L·W), true angle, true distance. Keep the
   bin edges of the round-1 report.
5. **Seed 2025:** the normal row and the A5 SNR row.

For each table give the round-1 value next to the new one. Say prominently if any conclusion changes
(we expect none: the baseline moved by 0.26°).

Also state in the report, for the paper's data section: the held-out test speech is **utterance-held-out but not
speaker-held-out** (all 213 speakers also occur in training), and the held-out noise is recording-held-out
(OpenSLR-28 against NoiseX-92 in training).

## R5. Validate the Neri implementation on `synthetic_both` (small training)

Purpose: check the baseline implementation in the setting that matches ours (no timing cue, no level cue),
where the authors publish a number.

- Repo `michaelneri/audio-distance-estimation`, current `main`; record the commit hash. Entry point
  `papers/rir-analysis/train_val_test.py` with its **default `CONFIG`**: configuration `synthetic_both`,
  `att_conf="onAll"`, 2 GRU layers, 50 epochs, five folds from `papers/rir-analysis/data/folds5.csv`.
  Only the RIR variant `full` is needed.
- **Run the code as shipped.** Do not patch the data module (in particular, leave its normalisation as it is)
  and do not use the modified launchers from the earlier reproduction attempts.
- Data: Zenodo record 10.5281/zenodo.23096979. `synthetic_baseline` is already under
  `/storage/data/neri_zenodo/publish`; check that `synthetic_both` is there too, otherwise download it.
- **Target:** 1.29 m, 95 % interval 1.17–1.41, relative MAE 0.29
  (their `papers/rir-analysis/README.md` and `results/variant_results.csv`).
- Report per-fold MAE, mean ± std, relative MAE, and whether the mean falls inside their interval. If it does
  not, list every difference from their setup you can find before trying anything else.

The earlier 0.171 m on `synthetic_baseline` stays as it is; do not chase `dataset_wav`.

## R6. dEchorate: source holdout, ten folds (heads-only fine-tuning)

The round-1 list asked for the same ten source-holdout folds as the Nov-12 report; A6 ran a three-draw
mic × source pilot instead. Run the ten folds with the locked model and the A6 protocol (heads-only, 8 epochs,
lr 1e-4, batch 8, seed 42, 8 train / 20 evaluation clips per RIR), all microphones in training, held-out sources
only in evaluation.

Per fold and pooled: number of train / test RIRs; before fine-tuning, after, after with permuted metadata —
raw angle, folded angle, distance; best constant per room-configuration × microphone on held-out labels and the
constant fitted on training labels (angle and distance); everything with and without S8 where S8 is held out.
Save `preds_zero_*.csv` and `preds_ft_*.csv` for every fold.

State in one line whether fine-tuning beats the constant on unseen sources, and whether it is better or worse
than before fine-tuning.

## R7. Lineage of the locked model (look up, no run)

`docs/final-model-declaration.md` says the locked model was warm-started from "`ckpt/epoch35.tar` from prior B1".
For the backbone table the paper must say exactly what the locked model started from. Report:

1. Which file was loaded: the vendor Rec-RIR checkpoint `REC-RIR-LOCALIZATION/ckpt/epoch35.tar`, or epoch 35 of
   our own earlier `m-vol-B1-drop` run? Give the path and the `-s` argument from `run_train.sh`.
2. What that checkpoint had been trained on (data, losses, number of epochs), and whether it had ever seen
   localization labels or any of the s2033 rooms.
3. Which parameters were loaded and which were initialised fresh (FiLM conditioners, localization read-out).
4. Total optimisation steps for the locked model (pretraining + our 40 epochs) against the A8 model (57 epochs
   from random initialisation), and the learning rate each had reached when it was selected. The locked model was
   early-stopped at about epoch 44 of a 60-epoch cosine schedule; give the learning rate at epoch 40.

## R8. Neri baselines on our corpus: same protocol, full training set

1. **Evaluation only (do this first):** re-evaluate the three existing checkpoints (`best_dist_only.pt`,
   `best_dist_angle.pt`, `best_dist_angle_meta.pt`) on the standard protocol. Report angle, mirror-folded angle
   and distance next to our model, our audio-only network and the A8 model from R4, all on the same 5000 clips.
2. **Training (after R5 has passed):** retrain the three variants on the **full 100k** training rooms instead of
   the 30k subsample, maximum 50 epochs, early-stopping patience 10, everything else as in round 1; evaluate on
   the standard protocol. Report next to the 30k results. If the numbers move by less than 0.05 m and 2°, say so
   and stop.
3. For the metadata-concatenation variant, report how the seven entries are scaled before concatenation and
   whether that matches the normalisation our FiLM input uses.

## R9. Backbone table: pretrained start, localization losses only — ONLY ON GO-AHEAD

Separates "pretrained backbone" from "reconstruction losses kept during training". Same architecture, corpus,
optimiser, schedule, batch size and number of epochs as the locked model; **same warm-start checkpoint as the
locked model** (see R7); the three reconstruction loss weights set to 0; angle and distance losses only.
Select the best epoch the same way; evaluate on the standard protocol; give validation curves next to those of
the locked model and of A8. Expected cost: about as long as A8 (roughly a day and a half on two Ada GPUs).

## R10. Twin with the real wall pattern — ONLY ON GO-AHEAD

The existing twin fits one reverberation time with near-uniform wall absorption. The real room has one to five
reflective surfaces per configuration and the rest absorbent. Generate a second twin in which each surface is
reflective or absorbent as encoded in the dEchorate room code, with absorption values chosen to match the
measured RT60 of the configuration, and evaluate the locked model on it without fine-tuning (same tables as B1:
overall, per source, per room configuration; raw, folded, distance). If the error on this twin rises toward the
measured level, the wall pattern is a main cause of the gap.

---

## Decisions for the paper author (not for the agent)

- Real-data section: present it as a stated limitation, or reopen the simulation work (B2, B3, R10).
- Whether the paper claims that the reconstruction losses help (needs R9) or only that the pretrained RIR
  backbone helps (R7 is enough).
- S8: exclude or footnote.
- Seeds: single paper model with the second seed as a separate row, or mean over both.

## Report format

One document. At the top, three lines: the R1 verdict (does fine-tuning beat the nearest-training-microphone
baseline), the R2 verdict, and the R5 result against 1.29 m. Then one section per item with a table of numbers
and one or two sentences on what was run. List anything that could not be completed and why.

---

## Corrections decided after this list was written (planner, 2026-12-06 to 2026-12-09)

- **Held-out-source constants (R1, R6):** any comparison on held-out sources uses a constant fitted on the
  **training** sources' labels (per room configuration and microphone). The constant fitted on the held-out labels
  is an oracle and may be reported only as such. State how the existing "35.4°" reference of the
  microphones-and-sources run was computed.
- **Permutation control:** the next-`group_key` permutation moves the microphone by only 4–10 cm for most RIRs.
  Where a permutation is used as evidence that the metadata matters, also report a swap between arrays within the
  same room configuration (A0_Mk ↔ A1_M(k+5)).
- **R6** is the same as twin-adapt phase 3 (source-holdout folds).
- Reports go to `reports/round2/<item>.md` on this branch.
