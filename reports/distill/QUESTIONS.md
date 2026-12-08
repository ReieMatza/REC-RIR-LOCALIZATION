# Distillation pilot: questions before launch

Written 2026-12-08 by the worker, for the planner and the author, about `EXPERIMENTS_DISTILL.md`. Nothing has been
trained or evaluated for this plan yet. Every number below comes from labels and from predictions that already
exist, and is reproduced by `scripts/distill/precheck_labels.py`. Its full output is in
`reports/distill/precheck_labels.txt`.

Sources of those numbers:
- labels: `rotated_entries.csv` of the locked-model evaluation in
  `/storage/reie/experiments/twin-adapt/pilot-step0/evals/dechorate_all_normal/`;
- pair index: `/storage/reie/data/twin-adapt-pairs/dechorate-arr01/index.csv`;
- predictions: the existing twin-adapt pilot evaluations (locked `best.tar` epoch 40 = step 0; P-twin and P-meas
  `epoch8`), standard dEchorate protocol (20 clips per RIR, SNR 20 dB, seed 42), held-out S3 + S7, A0/A1,
  220 RIRs.

Questions 1 and 2 are about the verdict. The rules fix verdicts before any results exist, so they are the ones
to settle now. Questions 3–8 are implementation details where the plan is open or does not match the code. Each
question gives my default.

**If no answer arrives before the code and pre-flight checks are done**, I will launch with:
- the defaults below for questions 3–8;
- the verdict criteria exactly as written in the plan;
- the extra metrics of questions 1 and 2 computed and reported, but not used as gates.

## Data facts behind the questions

- Pairs that pass the 2 ms alignment check: training S0 110, S1 105, S2 102, S6 99 (**416**); held-out S3 99,
  S7 92 (**191**); S8 78 (excluded).
- dEchorate has 11 room configurations × 10 microphone positions (A0_M00–M04, A1_M05–M09) per source. Each
  source has one fixed position. Within one source and array, the true angle varies by only 1–5° across rooms and
  microphones.
- So training covers **8 angle clusters** (4 sources × 2 arrays): 14, 32, 44, 63, 69, 91, 123, 157°.
  Held-out S3 + S7 are **4 clusters**:

  | | S3 | S7 |
  |---|---|---|
  | A0 | 88.1° | 108.5° |
  | A1 | 113.7° | 139.4° |

  All held-out angles lie inside the training range, so this tests interpolation between seen angles. Every
  room and every microphone position is seen in training.

## 1. Criterion 1 (r(angle) ≥ 0.5) passes without hearing the source

Most of the variance in the held-out angles is between the two arrays. A1 angles are 25–31° larger than A0
angles. That holds for every training source too, so it can be learned from the metadata alone.

| predictor on held-out S3 + S7 (220 RIRs) | r(predicted, true angle) |
|---|---|
| training-source constant (S0, S1, S2, S6), the reference the arms must beat | **0.771** |
| per-array mean of the held-out labels (oracle; knows only the array) | 0.772 |

Consequences:
- An arm that only learns the training-source median per microphone meets criterion 1, and so gets "Partial".
- The L control can reach that by memorising the 8 training clusters. "Partial" then does not separate the
  arms from memorisation.

**Proposal: a within-microphone criterion.** For every room configuration and microphone position, compare
the two held-out sources heard by the **same** microphone with the **same** metadata. Two candidate statistics:
- d = median prediction(S7) − median prediction(S3), compared with the true d (+20.5° on A0, +25.7° on A1);
- within-microphone r: correlation of predicted with true angle after subtracting each microphone's mean.

The training-source constant gives d = 0 everywhere. Values from existing predictions (110 microphone positions):

| model | sign of d correct | mean d A0 (true +20.5) | mean d A1 (true +25.7) | within-mic r |
|---|---|---|---|---|
| locked, step 0 | 0.33 | −68.9 | +17.0 | −0.099 |
| P-twin epoch8 | 0.48 | −23.7 | +9.6 | −0.050 |
| P-meas epoch8 | 0.49 | −32.4 | +20.7 | −0.004 |

None of the existing models separates S3 from S7 at the same microphone: they are at chance. This is the
actual question of the pilot ("new source positions").

**Question 1.** Should criterion 1 be replaced, or extended? Options, my preference first:
- (a) **Replace with:** the sign of d is correct at ≥ 75 % of microphone positions, **and** within-mic r ≥ 0.5.
- (b) Keep r(angle) ≥ 0.5 and also require within-mic r ≥ 0.5.
- (c) Require r(angle) to beat the training-source constant's 0.771.

The thresholds in (a) are my suggestion; please set them.

## 2. Criterion 3 (permuted metadata ≥ 10° worse) is out of reach

`eval_but.py --film_mode shuffle` gives each microphone position the metadata of the **next** `group_key` in
sorted order. Over the 110 microphone positions:
- **80 %** of donors are in the same array and the same room configuration (same RT60 and room size). Their
  microphone is only **4.0–10.0 cm** away (median 5.8 cm).
- The other 20 % are in the other array, 174–188 cm away.

So for 80 % of the RIRs the permuted metadata is almost the correct metadata. Even a model that uses the
metadata perfectly would barely change its output. In the twin-adapt pilot, permuting changed the error by less
than 2° for every checkpoint. With criterion 3 as written, **no arm can reach "Pass"**.

**Question 2.** Which permutation should define criterion 3? Options, my preference first:
- (a) Swap metadata between arrays within the same room configuration (A0_Mk ↔ A1_M(k+5)). The microphone moves
  about 1.8 m and the room stays the same. Keep the 10° threshold.
- (b) Draw the donor at random from microphone positions in the other array. Keep the 10° threshold.
- (c) Keep the current permutation and lower or drop the threshold.

I would report the current permutation as well in every case, for continuity with the pilot tables.

## 3. Which RIRs and which reference value for evaluation 1

Training-source constant (per room configuration and microphone; median of the labels of all training-source
RIRs) on held-out S3 + S7:

| held-out set | fit on S0, S1, S2, S6 | fit on S0, S1, S2, S6, S8 |
|---|---|---|
| all 220 measured RIRs | **45.77° raw / 0.812 m** | 43.16° / 0.903 m (reproduces the earlier 43.16°) |
| 191 pairs that pass the 2 ms check | 45.46° / 0.782 m | 42.86° / 0.892 m |

**Question 3.** The plan does not say whether evaluation 1 uses all 220 measured RIRs or only the 191 aligned
pairs.

**Default:** evaluate measured on all 220 RIRs, so the numbers compare with the pilot's 56.1° and 44.6°, and use
the 45.77° reference. Also report the 191-pair subset. Items 3 and 5 need the twin, so they use the 191 pairs.

## 4. Width of the new FiLM generators

The plan says the new FiLM generators have "the same form as the existing ones (MLP, one 16-unit hidden layer)".
The existing `FiLMConditioner` has a hidden layer of `num_room_params × 2 = 14` units.

**Default:** 14 units, the same class (`FiLMConditioner(identity_init=True)`). That is what "same form" gives.

## 5. Where z is read

The angle head reads the embedding after `film_conditioner`. The radius head reads the same embedding after a
further `film_radius`.

**Default:** z = the input of `angle_fc1`, i.e. the output of `embedding_1dconv` after `film_conditioner`. This is
96-dimensional.

## 6. D-film: FiLM generators inside the heads

"The existing FiLM generators" include three inside the heads:
- `film_angle_1` and `film_angle_2`, between the angle head's linear layers;
- `film_radius`, before the radius head.

Training them changes the heads' mapping from z to logits, although the heads are meant to stay frozen.

**Default:** in D-film, these three stay frozen. Trainable FiLM in D-film:
- the 6 CTF-trunk FiLM;
- the 2 `embedding_1dconv` FiLM;
- `film_conditioner`;
- the 9 new sites (after the encoder, after the 2 noise layers, after the 6 speech layers).

## 7. BatchNorm in the embedding

`embedding_1dconv.bn1` (BatchNorm1d) is inside the trainable part in D, L and D-film. With per-GPU batch 2
(about 1 real + 1 synthetic clip per micro-batch), its running statistics would follow the mix of the real and
synthetic halves and drift away from the teacher's.

**Default:** keep this BatchNorm in eval mode: running statistics fixed, affine parameters trainable. This is
how the pilot handled it (`freeze_loc_readout_bn_eval`).

## 8. Order and GPUs

The plan and the handoff assume one RTX A6000. This pod has **two** RTX 6000 Ada (48 GB each), both idle.

**Default:** run D on GPU 0 and L on GPU 1 at the same time, then D-film. The arms are independent and seeded, so
the results are the same as running them one after another, and about 6 h are saved. The second GPU then goes to
the queue (task 3, then task 4).

## Pre-flight checks before launch (no question; for information)

- **Teacher on the twin as it is stored in the pairs.** 294 of the 685 measured responses have a negative direct
  peak. `rir_target` is scaled to the same signed peak, so the teacher hears a polarity-flipped twin for those
  pairs. Polarity does not explain the collapse: the locked model's edge fraction is 0.66 with a negative peak
  and 0.74 with a positive one (748 RIRs × 20 clips). Before training, I will check that the locked model on
  `rir_target` of S3 + S7 gives the twin ceiling (20.4°). If it does not, I will report it and wait.
- The D-film identity check at step 0 (20 clips, max |difference| < 1e-5).
- σ_d and σ_c from 2000 twin clips of the training pairs, saved before training.
