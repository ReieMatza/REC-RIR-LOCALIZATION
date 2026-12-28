# W1 and W2: decay time and reflection waveform

Plan: `EXPERIMENTS_SOUNDSPACES.md`, amendment 2026-12-28 (evening). Evaluation only.

## Readings (rules fixed in advance)

- **W1, is it the decay-time mismatch? PARTIAL, g = 0.30** (explains ≥ 0.6, does not explain ≤ 0.2). With the RT60 matched, the raw error on SoundSpaces at scattering 0 falls from 68.3° to 57.4°; the HT twin is at 32.2°.
- **W2, does the model depend on the waveform of each reflection? PARTIAL, largest f = 0.33** (sensitive ≥ 0.5, insensitive if all < 0.2). Rebuild control passed: 32.2° against the twin's 32.2°.

| variant | raw error | f | edge fraction | energy within 0.5 dB |
|---|---|---|---|---|
| V1, random sign, 0–50 ms | 45.9° | 0.28 | 0.12 | yes |
| V2, noise burst, 0–50 ms | 48.5° | 0.33 | 0.17 | **no** (−0.69 dB in 0–5 ms above 4 kHz) |
| V3, phase scramble, 0–50 ms | 45.0° | 0.26 | 0.06 | not required; −5.0 dB in 0–5 ms |
| V4, random sign, 0–5 ms | 37.6° | 0.11 | 0.09 | yes |

## What this says

- **The model does use the waveform of the reflections, but that accounts for about a third of the gap to the measured RIRs at most.** V1 is the clean case: same arrival times, energies within 0.5 dB, only the signs drawn at random, and
  the raw error rises by 13.7°. Random signs in the first 5 ms alone (2–5 reflections) add 5.4°.
- **None of the changes gives the measured failure.** The edge fraction stays at 0.06–0.17, against 0.71 on measured RIRs. V1 and V2 also keep most of the order of the sources (units correct 11 and 10 of 12, the twin 11, measured 3).
- **SoundSpaces is not explained by the decay time alone.** After matching, it is still 25.2° above the twin. V1 and V2 imitate its random signs and bursts and cost 14–16° on the twins, so rendering style is a plausible part of the rest.
  Whether the two add up was not tested.

## Limits

- **V3 is not a pure waveform change.** Scrambling the phase spreads the energy evenly over 0–50 ms, so the first 5 ms lose 5 dB and arrival times are lost too.
- **V2 misses the 0.5 dB check in one of four measures,** so a small spectral change comes with it. Its result is close to V1's.
- **One random draw per RIR** (`default_rng(31)`), so the spread over draws is unknown.
- **Without S8** (extra, not the reading), f is 0.35 (V1), 0.36 (V2), 0.51 (V3) and 0.15 (V4), and g is 0.31. V3 would pass 0.5 there, with the limits above.

## Setup

Locked `best.tar`, zero-shot, metadata with height ≥ 2.5 m and RT60 ≥ 0.2 s; 685 dEchorate A0/A1 ID RIRs, 20 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`. The HT twin, measured and SS2 rows are
the SS2 predictions, not a rerun: same code, clips and RIR order, and SS2 showed that a rerun reproduces them (≥ 99.96 % identical clips).

- **W1:** one factor k per configuration on all six absorption coefficients, found at scattering 0 so that the median RT60 (T20, as in SS1) matches the HT twins; the same k is used at scattering 0.3, so that only scattering differs between
  the two rows. The search on 10 RIRs left two configurations outside 5 % over all their RIRs (001000 −6.0 %, 011110 −8.4 %). Their k was refined on all their RIRs and they were rendered again, before any W1 evaluation. At scattering 0
  all are now within 3.4 %. At scattering 0.3 one is outside 5 % (000010, −5.7 %).
- **W2 rebuild:** image sources with gpuRIR's pulse (sinc × 8 ms Hann window). gpuRIR flips the sign at every bounce, so the amplitude is Π(−β)/(4πd), not the Πβ/d of the plan; with that sign the rebuild equals the stored twins to 16-bit
  rounding (residual energy ≤ 2e-7 over 0–48 ms, all 685 RIRs). 302–503 reflections per RIR within 50 ms, 2–5 within 5 ms.
- **W2 variants:** the direct sound's own pulse is never changed. V4 uses V1's signs. V3 acts on 0.5–50 ms after the direct sound, with 2 ms equal-power crossfades. Units correct = E1's 12 units, as in SS2.

## Tables, W1: PARTIAL, g = +0.30

| RIRs | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | units correct (of 12) | g |
|---|---|---|---|---|---|---|---|
| HT twin (image source) | 32.2 | 14.0 | 0.24 | 0.04 | +0.34 | 11 | – |
| SS2, scattering 0 | 68.3 | 30.7 | 0.63 | 0.20 | +0.04 | 8 | – |
| RT60-matched, scattering 0 | 57.4 | 29.2 | 0.44 | 0.14 | +0.08 | 8 | +0.30 |
| SS2, scattering 0.3 | 60.2 | 27.2 | 0.62 | 0.05 | +0.03 | 8 | – |
| RT60-matched, scattering 0.3 | 51.4 | 23.8 | 0.46 | 0.06 | +0.06 | 8 | +0.31 (descriptive) |
| measured (clamped metadata) | 81.1 | 40.3 | 0.95 | 0.71 | +0.03 | 3 | – |

| configuration | k | HT twin RT60 (s) | matched, scattering 0 (s) | same k, scattering 0.3 (s) |
|---|---|---|---|---|
| dEchorate_000000 | 0.791 | 0.194 | 0.193 (-0.7%) | 0.188 (-3.0%) |
| dEchorate_000001 | 0.764 | 0.195 | 0.202 (+3.4%) | 0.197 (+0.9%) |
| dEchorate_000010 | 0.810 | 0.193 | 0.189 (-2.2%) | 0.182 (-5.7%) |
| dEchorate_000100 | 0.782 | 0.194 | 0.196 (+1.0%) | 0.190 (-1.7%) |
| dEchorate_001000 | 0.779 | 0.194 | 0.197 (+1.3%) | 0.191 (-1.4%) |
| dEchorate_010000 | 0.764 | 0.199 | 0.202 (+1.5%) | 0.197 (-1.4%) |
| dEchorate_011000 | 0.746 | 0.373 | 0.383 (+2.6%) | 0.387 (+3.6%) |
| dEchorate_011100 | 0.773 | 0.371 | 0.380 (+2.6%) | 0.384 (+3.7%) |
| dEchorate_011110 | 0.676 | 0.702 | 0.700 (-0.4%) | 0.719 (+2.3%) |
| dEchorate_011111 | 0.672 | 0.904 | 0.910 (+0.6%) | 0.934 (+3.3%) |
| dEchorate_020002 | 0.773 | 0.284 | 0.279 (-1.9%) | 0.280 (-1.7%) |

## Tables, W2: PARTIAL; rebuild 32.2° against the twin's 32.2° (control OK)

| RIRs | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | units correct (of 12) | f |
|---|---|---|---|---|---|---|---|
| HT twin (image source) | 32.2 | 14.0 | 0.24 | 0.04 | +0.34 | 11 | – |
| rebuild | 32.2 | 14.0 | 0.24 | 0.04 | +0.34 | 11 | – |
| V1, random sign | 45.9 | 26.6 | 0.32 | 0.12 | +0.29 | 11 | +0.28 |
| V2, noise burst | 48.5 | 26.7 | 0.31 | 0.17 | +0.22 | 10 | +0.33 |
| V3, phase scramble | 45.0 | 27.3 | 0.33 | 0.06 | +0.09 | 8 | +0.26 |
| V4, random sign, first 5 ms | 37.6 | 18.1 | 0.30 | 0.09 | +0.34 | 10 | +0.11 |
| measured (clamped metadata) | 81.1 | 40.3 | 0.95 | 0.71 | +0.03 | 3 | – |

Energy after the direct sound relative to it (dB), median over 685 RIRs; in brackets the difference from the rebuild.

| RIRs | 0–5 ms | 5–50 ms | 0–5 ms, > 4 kHz | 5–50 ms, > 4 kHz | all within 0.5 dB |
|---|---|---|---|---|---|
| rebuild | -0.6 (+0.00) | +3.3 (+0.00) | -0.6 (+0.00) | +2.9 (+0.00) | – |
| V1, random sign | -0.9 (-0.30) | +3.3 (-0.05) | -1.0 (-0.37) | +3.2 (+0.30) | yes |
| V2, noise burst | -0.7 (-0.16) | +3.3 (-0.05) | -1.3 (-0.69) | +3.2 (+0.27) | **no** |
| V3, phase scramble | -5.6 (-5.01) | +4.1 (+0.80) | -5.9 (-5.30) | +4.1 (+1.12) | – |
| V4, random sign, first 5 ms | -0.9 (-0.31) | +3.3 (-0.01) | -1.0 (-0.38) | +2.9 (-0.01) | yes |
| HT twin (image source) | -0.6 | +3.3 | -0.6 | +2.9 | – |
| measured (clamped metadata) | -0.3 | +1.4 | +0.3 | +0.5 | – |
| SS2, scattering 0 | -1.2 | +1.4 | -0.9 | +0.9 | – |

Raw error (°) per array × source; largest change: V2, noise burst.

| cell | rebuild | V1 | V2 | V3 | V4 | measured | f, largest | edge rebuild / largest / measured |
|---|---|---|---|---|---|---|---|---|
| A0 S0 | 13.6 | 53.5 | 37.1 | 85.2 | 40.2 | 50.2 | +0.64 | 0.00 / 0.04 / 0.56 |
| A0 S1 | 103.3 | 75.7 | 77.5 | 18.9 | 99.0 | 124.5 | -1.21 | 0.00 / 0.14 / 0.94 |
| A0 S2 | 8.0 | 30.9 | 26.3 | 31.8 | 16.9 | 74.8 | +0.27 | 0.00 / 0.06 / 0.78 |
| A0 S3 | 23.0 | 42.9 | 41.3 | 47.5 | 28.5 | 81.6 | +0.31 | 0.00 / 0.09 / 0.75 |
| A0 S6 | 13.5 | 31.1 | 32.7 | 21.3 | 24.5 | 40.6 | +0.71 | 0.00 / 0.10 / 0.47 |
| A0 S7 | 12.4 | 38.1 | 44.2 | 67.9 | 15.0 | 62.0 | +0.64 | 0.00 / 0.09 / 0.50 |
| A0 S8 | 100.2 | 119.8 | 130.1 | 32.4 | 104.4 | 163.6 | +0.47 | 0.33 / 0.40 / 0.73 |
| A1 S0 | 3.9 | 21.5 | 27.3 | 32.4 | 9.8 | 99.2 | +0.25 | 0.00 / 0.29 / 0.91 |
| A1 S1 | 7.0 | 28.5 | 29.6 | 108.8 | 27.3 | 31.9 | +0.91 | 0.00 / 0.20 / 0.76 |
| A1 S2 | 29.3 | 47.7 | 51.0 | 36.0 | 32.0 | 84.7 | +0.39 | 0.00 / 0.11 / 0.85 |
| A1 S3 | 5.0 | 30.7 | 26.3 | 18.6 | 12.6 | 82.6 | +0.27 | 0.00 / 0.07 / 0.87 |
| A1 S6 | 29.3 | 40.3 | 53.9 | 60.2 | 22.5 | 80.7 | +0.48 | 0.00 / 0.18 / 0.68 |
| A1 S7 | 10.4 | 22.6 | 25.9 | 22.3 | 17.0 | 41.1 | +0.50 | 0.00 / 0.17 / 0.46 |
| A1 S8 | 124.1 | 90.2 | 112.9 | 31.4 | 104.0 | 155.0 | -0.36 | 0.42 / 0.50 / 0.69 |

Without S8 (extra), raw (°): HT twin (image source) 21.5, measured (clamped metadata) 71.2, SS2, scattering 0 55.9, SS2, scattering 0.3 46.6, rebuild 21.6, V1, random sign 38.7, V2, noise burst 39.4, V3, phase scramble 46.7, V4, random sign, first 5 ms 29.0, RT60-matched, scattering 0 45.2, RT60-matched, scattering 0.3 36.6.

## Reproduce

`scripts/soundspaces/w1.py`, `w1.py refine` (SoundSpaces venv); `w2.py build`, `w.py run <rows>`, `w.py signal <rows>`, `w.py report`, `w_report.py` (project venv). Predictions: `/storage/reie/experiments/soundspaces/ss2/w*`.
