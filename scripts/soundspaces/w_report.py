#!/usr/bin/env python3
"""Assemble reports/soundspaces/W.md: fixed text + W/tables.md (written by w.py report)."""
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports/soundspaces"
(R / "W.md").write_text(f"""# W1 and W2: decay time and reflection waveform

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

{(R / "W/tables.md").read_text().replace("## W", "## Tables, W")}
## Reproduce

`scripts/soundspaces/w1.py`, `w1.py refine` (SoundSpaces venv); `w2.py build`, `w.py run <rows>`, `w.py signal <rows>`, `w.py report`, `w_report.py` (project venv). Predictions: `/storage/reie/experiments/soundspaces/ss2/w*`.
""")
