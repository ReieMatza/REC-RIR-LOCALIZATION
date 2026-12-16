# ID-distill stage 1b: where the teacher's twin failures come from

Plan: `EXPERIMENTS_ID_DISTILL.md`, sections 1b.1–1b.3. Evaluation only, no training. Locked `best.tar` throughout.

## Reading (1b.3, as fixed in advance): **NEITHER**

| condition | threshold | result | met? |
|---|---|---|---|
| **Range explains the flips:** one variant meets all four | | | **no** |
| – twin raw error on A0 | ≤ 25° | H 40.7, T 43.7, HT 35.5 | no |
| – twin raw error on A1 | ≤ 25° | H 33.5, T 32.6, HT 29.0 | no |
| – S8 raw on A0 | ≤ 45° | H 112.0, T 151.1, HT 100.2 | no |
| – S8 raw on A1 | ≤ 45° | H 130.1, T 150.1, HT 124.1 | no |
| **Endfire weakness:** synthetic raw error, 0–20° | ≥ 39.1° (2 × 19.56°) | 25.2 (1.29 ×) | no |
| **Endfire weakness:** synthetic raw error, 160–180° | ≥ 39.1° | 15.9 (0.81 ×) | no |

I read the endfire condition as applying to each range separately, and fixed that before seeing results. Pooling both ranges gives 20.5° (1.05 ×), so the reading is the same.

**In short:** moving the twins into the corpus range helps (42.2° → 32.2° with both changes) but does not remove the failures. The failures are not a general weakness at endfire either.
They sit in three of the 14 array × source cells.

## 1. Synthetic error by angle (1b.1)

Standard protocol: locked corpus test split, n = 5000, SNR U[5, 20] dB, held-out C2 speech and noise, seed 2024. I found no stored per-clip predictions of the reference run, so I reran the model
on the same cached clips. This reproduces the reference exactly: **19.557° / 0.258 m**.

| set | n | raw mean (°) | raw median (°) | folded mean (°) | flip rate | × overall raw |
|---|---|---|---|---|---|---|
| overall | 5000 | 19.6 | 8.0 | 10.4 | 0.042 | 1.00 |
| 0–20° | 555 | 25.2 | 5.0 | 7.4 | 0.114 | 1.29 |
| 160–180° | 569 | 15.9 | 4.0 | 7.3 | 0.049 | 0.81 |
| 20–160° | 3876 | 19.3 | 9.0 | 11.3 | 0.031 | 0.99 |
| 0–20°, elevation < 15° / ≥ 15° | 341 / 214 | 23.6 / 27.7 | 4.0 / 6.0 | 7.2 / 7.9 | 0.106 / 0.126 | 1.21 / 1.42 |
| 160–180°, elevation < 15° / ≥ 15° | 384 / 185 | 14.4 / 19.1 | 4.0 / 4.0 | 6.6 / 8.9 | 0.047 / 0.054 | 0.74 / 0.98 |

![synthetic error and flip rate by angle](stage1b/synthetic_by_angle.png)

- At endfire the median error is small (4–5°) and the folded error is the lowest of all angles. The mean is raised by a minority of flips.
- By offset sy − my the worst bins are 0–0.1 m (26.5°) and 0.1–0.25 m (25.4°), against 17.7° above 1 m. By elevation: 17.5° (0–10°), 21.5° (10–20°), 22.9° (20–35°).
- Flips as defined (raw > 90°, folded < 30°) cannot occur for true angles between 60° and 120°.
- Extra: 52 test clips resemble S8 (endfire ranges, 0.5–1.2 m, elevation 20–27°). They give 31.0° raw and a flip rate of 0.13, far below S8 on the twins (0.90).

All bins: `stage1b/synthetic.md`.

## 2. Re-simulated twins (1b.2)

H: room height 2.5 m. T: RT60 = max(RT60, 0.2 s). HT: both. All 685 dEchorate ID RIRs, with the stored positions and absorption-weight draws. dEchorate protocol: 20 clips per RIR, SNR 20 dB, seed 42,
`reie_validation_speech_quick.txt`, `reie_train_noise.txt`.

| set | variant | raw (°) | folded (°) | distance (m) | flip rate | within-mic r | order accuracy |
|---|---|---|---|---|---|---|---|
| pooled | original | 42.2 | 17.8 | 0.30 | 0.12 | +0.20 | 0.62 |
| | H | 37.0 | 15.6 | 0.32 | 0.10 | +0.28 | 0.66 |
| | T | 38.0 | 16.3 | 0.24 | 0.11 | +0.23 | 0.64 |
| | **HT** | **32.2** | 14.0 | 0.24 | 0.08 | +0.34 | 0.69 |
| A0 | original | 47.8 | 21.4 | 0.30 | 0.10 | +0.01 | 0.57 |
| | H | 40.7 | 17.9 | 0.33 | 0.07 | +0.09 | 0.61 |
| | T | 43.7 | 20.1 | 0.24 | 0.08 | +0.01 | 0.58 |
| | **HT** | **35.5** | 16.6 | 0.26 | 0.05 | +0.17 | 0.65 |
| A1 | original | 37.0 | 14.5 | 0.30 | 0.14 | +0.31 | 0.67 |
| | H | 33.5 | 13.4 | 0.31 | 0.12 | +0.38 | 0.69 |
| | T | 32.6 | 12.8 | 0.23 | 0.12 | +0.34 | 0.69 |
| | **HT** | **29.0** | 11.5 | 0.22 | 0.10 | +0.44 | 0.73 |

Raw error (°) per array × source:

| variant | A0 S0 | A0 S1 | A0 S2 | A0 S3 | A0 S6 | A0 S7 | A0 S8 | A1 S0 | A1 S1 | A1 S2 | A1 S3 | A1 S6 | A1 S7 | A1 S8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 26.0 | **105.3** | 19.6 | 26.2 | 27.5 | 18.9 | **152.1** | 17.4 | 7.0 | 36.5 | 15.5 | 17.3 | 21.8 | **151.0** |
| H | 15.0 | **107.0** | 15.1 | 25.0 | 21.0 | 18.2 | **112.0** | 9.6 | 11.5 | 31.2 | 11.4 | 29.8 | 17.1 | **130.1** |
| T | 25.1 | **100.4** | 11.9 | 23.5 | 19.9 | 15.6 | **151.1** | 9.0 | 4.7 | 34.1 | 8.2 | 14.0 | 15.4 | **150.1** |
| HT | 13.6 | **103.2** | 8.0 | 22.9 | 13.4 | 12.4 | **100.2** | 3.9 | 7.0 | 29.3 | 4.9 | 29.2 | 10.5 | **124.1** |

- **S8:** raising the height lowers the error on both arrays; RT60 does almost nothing. With HT, 57 % (A0) and 75 % (A1) of the S8 RIRs still have a median error above 60°.
- **A0 × S1 is not a flip.** The true angle is 11–16° and its mirror about 166°, but the median prediction is 117–119° at all five microphones. No variant helps.
- **Configuration 000000 (RT60 0.14 s)** is the one that gains most from RT60: 72.6° → 40.1° with T. The other five configurations below 0.2 s gain 1.5–4.3°.
- With HT, every configuration is at 25.2–36.3° raw.
- Extra, without S8: pooled 28.2° (original) and 21.5° (HT). With HT, A0 is at 29.1° and A1 at 14.1°.

Folded error, distance and flip rate per cell and per configuration: `stage1b/twins.md`.

**Checks**
- Replaying the unchanged variant gives the stored wav for all 685 twins within one 16-bit step.
- The original twins' predictions are those of stage 1 (same RIRs, order, speech and noise). Where T changes nothing (RT60 ≥ 0.2 s), 99.95 % of the 5800 clip predictions equal the original ones.
- The absorption draws were kept even where they fit the new room less well. Largest RT60 fit error: H 0.027 s (above 5 ms for 9 RIRs, all at RT60 0.14 s), T and HT below 0.001 s.

## 3. For the planner

1. **Gate (c) is out of reach of the range change alone.** HT puts the rooms inside the corpus range and still gives 35.5° / r +0.17 on A0 and 29.0° / r +0.44 on A1 (gate: ≤ 25° and r ≥ 0.6 on each).
   Fine-tuning could also help in other ways, so this is not proof that stage 2 fails, but it argues against running stage 2 as written.
2. **The failures may be ordinary rare errors that land on fixed positions (a hypothesis, not tested).** The locked model is more than 60° wrong on 9.3 % of the synthetic clips.
   dEchorate has only 14 array × source cells, with microphones a few centimetres apart, repeated over 11 configurations. Three bad cells then count as 128 of the 685 RIRs.
   A direct test needs no training: simulate synthetic RIRs in the dEchorate room with sources and microphones moved by 0.1–0.5 m around the failing positions.
3. **The low-RT60 end is weak inside the corpus too:** 27.4° raw on the 341 synthetic clips with RT60 < 0.3 s. Low rooms are not: 19.9° on the 741 clips with height < 3 m.

## Commands

`/storage/reie/.venv_custom_ssh/bin/python`, from the repo root: `scripts/id_distill/synth_angle.py`; `scripts/id_distill/resim_twins.py build`, then `run`; `scripts/id_distill/stage1b_tables.py`.
Code: commit 0c75b63. Hardware: 1 × RTX 6000 Ada. No W&B run (nothing was trained). New twins and per-clip predictions: `/storage/reie/experiments/id-distill/stage1b/`.
