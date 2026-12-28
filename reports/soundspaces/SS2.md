# SS2: does the locked model fail on SoundSpaces twins as on the measured RIRs?

Plan: `EXPERIMENTS_SOUNDSPACES.md`, section SS2. Evaluation only.

## Control off

**The control failed: S(0) is 36.1° above the HT twin (limit 5°), and its edge fraction is 0.16 higher (limit 0.1).** The reading is therefore confounded.

## Reading: PARTIAL (confounded)

Raw error T = 32.2° (HT twin), M = 81.1° (measured).

| scattering c | S(c) | f(c) | edge fraction |
|---|---|---|---|
| 0 (control) | 68.3° | 0.74 | 0.20 |
| 0.1 | 66.5° | **0.70** | 0.11 |
| 0.3 | 60.2° | 0.57 | 0.05 |
| 0.6 | 54.1° | 0.45 | 0.03 |

The best f above c = 0 is 0.70 (needed ≥ 0.6), but its edge fraction is 0.11 (needed ≥ 0.4), which is the plan's "partial".

**What this does and does not say:**
- **It does not support scattering as the cause.** The error is largest with no scattering at all and falls as scattering increases (68 → 67 → 60 → 54°); at the engine's own reflection level it stays flat (56–58°, extra rows). Without the control the partial reading would look like evidence
  for scattering; it is not.
- **Something else in the engine breaks the model.** Same room, positions and wall absorption as the HT twins, no scattering, no diffraction, and the error doubles. SS1 lists known differences: faster decay (RT60 0.15 s
  against 0.22 s, while the model is told the twin's RT60) and 1–2 dB less energy after the direct sound. In addition, in the single-wall tests the engine drew a reflection as a short burst whose sign does not follow the number of
  bounces, where gpuRIR gives one clean pulse whose sign flips at every bounce (corrected 2026-12-28 evening: an earlier version said "positive pulse"). Which of these matters was not tested.
- **The failure looks different from the measured one.** On measured RIRs 71 % of predictions sit at the edges (0° or 180°); on SoundSpaces 3–20 %. Within-microphone r is lost in both (about 0).

## Main table

Locked `best.tar`, zero-shot, metadata with height ≥ 2.5 m and RT60 ≥ 0.2 s; 685 dEchorate A0/A1 ID RIRs, 20 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`; the same speech and noise in every row.
Raw, folded and distance errors are clip-level means; edge fraction and within-mic r as in E1.

| RIRs | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | units correct (of 12) | f(c) |
|---|---|---|---|---|---|---|---|
| HT twin (image source) | 32.2 | 14.0 | 0.24 | 0.04 | +0.34 | 11 | – |
| SoundSpaces, scattering 0 (control) | 68.3 | 30.7 | 0.63 | 0.20 | +0.04 | 8 | +0.74 |
| SoundSpaces, scattering 0.1 | 66.5 | 29.5 | 0.66 | 0.11 | +0.03 | 8 | +0.70 |
| SoundSpaces, scattering 0.3 | 60.2 | 27.2 | 0.62 | 0.05 | +0.03 | 8 | +0.57 |
| SoundSpaces, scattering 0.6 | 54.1 | 23.9 | 0.63 | 0.03 | -0.02 | 8 | +0.45 |
| measured (clamped metadata) | 81.1 | 40.3 | 0.95 | 0.71 | +0.03 | 3 | – |
| SoundSpaces, scattering 0 (control), engine's own reflection level | 55.7 | 28.1 | 0.85 | 0.07 | -0.00 | 8 | +0.48 |
| SoundSpaces, scattering 0.1, engine's own reflection level | 55.5 | 28.4 | 0.87 | 0.07 | -0.00 | 9 | +0.48 |
| SoundSpaces, scattering 0.3, engine's own reflection level | 55.8 | 27.6 | 0.97 | 0.04 | -0.09 | 9 | +0.48 |
| SoundSpaces, scattering 0.6, engine's own reflection level | 57.6 | 30.0 | 1.09 | 0.02 | -0.18 | 8 | +0.52 |

- **Units correct** are E1's 12 units (fold × array, both held-out sources in the right order at most microphone positions). A single array × source cell, as the plan words it, has no order to judge.
- **Check:** the twin and measured rows were rerun here and give the stored stage 1b / 1c predictions (99.96 % and 100 % identical clips). The 21.5° quoted in the plan is the HT twin without S8.
- **Without S8** (extra): twin 21.5°, measured 71.2°, c = 0 / 0.1 / 0.3 / 0.6: 55.9 / 54.3 / 46.6 / 40.0°, so f = 0.69 / 0.66 / 0.51 / 0.37. Same picture.
- **Extra rows.** With the engine's own reflection level (no 1/√π factor) the control is off as well (55.7°, 23.5° above the twin) and scattering changes almost nothing (55.5–57.6°, f 0.48–0.52, edge fraction ≤ 0.07). The plan's rule would again give "partial" with the control off, so the conclusion does not depend on the scaling. The fall of the error with scattering does: it appears only with the scaled level.

## Per cell

Raw error (°) per array × source; f and edge fraction for the setting with the largest change (SoundSpaces, scattering 0.1).

| cell | HT twin | c = 0 | c = 0.1 | c = 0.3 | c = 0.6 | measured | f, largest | edge twin / largest / measured | toward measured |
|---|---|---|---|---|---|---|---|---|---|
| A0 S0 | 13.6 | 34.4 | 34.7 | 33.5 | 27.7 | 50.2 | +0.58 | 0.00 / 0.00 / 0.56 | yes |
| A0 S1 | 103.2 | 121.8 | 121.4 | 111.8 | 105.7 | 124.5 | +0.86 | 0.00 / 0.00 / 0.94 | yes |
| A0 S2 | 8.0 | 49.5 | 49.7 | 30.3 | 20.7 | 74.8 | +0.62 | 0.00 / 0.27 / 0.78 | yes |
| A0 S3 | 22.9 | 59.2 | 54.3 | 52.3 | 47.2 | 81.6 | +0.54 | 0.00 / 0.09 / 0.75 | yes |
| A0 S6 | 13.4 | 55.6 | 52.5 | 45.6 | 42.1 | 40.6 | +1.44 | 0.00 / 0.00 / 0.47 | yes |
| A0 S7 | 12.4 | 37.2 | 32.3 | 21.3 | 15.4 | 62.0 | +0.40 | 0.00 / 0.00 / 0.50 | yes |
| A0 S8 | 100.2 | 164.6 | 164.8 | 164.3 | 163.1 | 163.6 | +1.02 | 0.33 / 0.00 / 0.73 | yes |
| A1 S0 | 3.9 | 92.7 | 101.7 | 91.1 | 76.2 | 99.2 | +1.03 | 0.00 / 0.02 / 0.91 | yes |
| A1 S1 | 7.0 | 22.7 | 18.3 | 15.2 | 10.6 | 31.9 | +0.46 | 0.00 / 0.11 / 0.76 | yes |
| A1 S2 | 29.3 | 55.7 | 54.4 | 49.9 | 45.1 | 84.7 | +0.45 | 0.00 / 0.02 / 0.85 | yes |
| A1 S3 | 4.9 | 58.2 | 55.6 | 41.7 | 28.6 | 82.6 | +0.65 | 0.00 / 0.37 / 0.87 | yes |
| A1 S6 | 29.2 | 17.5 | 16.9 | 16.1 | 14.4 | 80.7 | -0.24 | 0.00 / 0.00 / 0.68 | no |
| A1 S7 | 10.5 | 66.0 | 58.4 | 46.5 | 41.8 | 41.1 | +1.57 | 0.00 / 0.00 / 0.46 | yes |
| A1 S8 | 124.1 | 164.7 | 158.6 | 166.1 | 165.3 | 155.0 | +1.12 | 0.42 / 0.69 / 0.69 | yes |

At c = 0.1 the error moves toward the measured one in 13 of 14 cells (all but A1 × S6). It already does so at c = 0, so this is the engine, not scattering.

## Signal check (no model)

Energy after the direct sound relative to it (dB), median over the 685 RIRs.

| RIRs | 0–5 ms | 5–50 ms | 0–5 ms, > 4 kHz | 5–50 ms, > 4 kHz | mean abs. difference from measured (dB) |
|---|---|---|---|---|---|
| HT twin (image source) | -0.6 | +3.3 | -0.6 | +2.9 | 1.4 |
| SoundSpaces, scattering 0 (control) | -1.2 | +1.4 | -0.9 | +0.9 | 0.6 |
| SoundSpaces, scattering 0.1 | -1.2 | +1.4 | -0.7 | +1.0 | 0.6 |
| SoundSpaces, scattering 0.3 | -1.7 | +2.1 | -1.4 | +1.7 | 1.2 |
| SoundSpaces, scattering 0.6 | -2.1 | +2.1 | -1.7 | +1.7 | 1.4 |
| measured (clamped metadata) | -0.3 | +1.4 | +0.3 | +0.5 | 0.0 |
| SoundSpaces, scattering 0 (control), engine's own reflection level | +3.8 | +6.3 | +4.1 | +5.9 | 4.6 |
| SoundSpaces, scattering 0.1, engine's own reflection level | +3.8 | +6.4 | +4.3 | +5.9 | 4.6 |
| SoundSpaces, scattering 0.3, engine's own reflection level | +3.3 | +7.0 | +3.5 | +6.7 | 4.7 |
| SoundSpaces, scattering 0.6, engine's own reflection level | +2.9 | +7.1 | +3.3 | +6.6 | 4.5 |

Closest to measured among the four settings: SoundSpaces, scattering 0.1. Scattering 0 and 0.1 are equally close (0.6 dB), the HT twin is at 1.4 dB. Direct sound = ±0.5 ms around the known direct sample; "0–5 ms" starts 0.5 ms after it.

The energies are not what separates the rows: the setting closest to the measured energies is not one where scattering does the work, and more scattering moves away from the measured RIRs.

## Reproduce

`scripts/soundspaces/render.py s00 s01 s03 s06` (SoundSpaces venv), `ss2.py run <rows>`, `ss2.py report`, `ss2_report.py reports/soundspaces/SS2/extra_rows.txt` (project venv). Predictions: `/storage/reie/experiments/soundspaces/ss2/`. Metrics: `SS2/metrics.json`.
