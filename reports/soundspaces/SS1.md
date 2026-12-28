# SS1: SoundSpaces 2.0 feasibility

Plan: `EXPERIMENTS_SOUNDSPACES.md`, section SS1. No model.

## Outcome

- **Control: PASS after a speed-of-sound correction, FAIL as delivered.** The engine as delivered puts first-order reflections 0.16–0.31 ms late (medians), and **50 of 50** control RIRs had an arrival off by more
  than 0.25 ms. The cause is units, not positions: the engine's reflections travel at about 339.5 m/s, its direct sound at 344 m/s, the twins at 343 m/s. That was measured separately, on one reflecting wall with
  paths of 4.7–46 m. With the reflection geometry scaled by 339.5/343, **0 of 50** fail (largest error 0.16 ms). Same gate and limit both times.
- **The two simulators do not agree on energy.** With scattering 0 the SoundSpaces RIRs decay faster than the HT twins. See "Energy" below. The control in SS2 therefore carries this difference as well.
- **Diffraction adds nothing in this room.** An empty convex box has no edges to diffract around. With diffraction on or off, the energies differ by no more than about 1.5 % (one position, scattering 0 and 0.3).
  In SS2 the settings above 0 test scattering only.
- **Direct path only: yes.** `indirect = 0` in the configuration renders the direct sound alone (one sample at 48 kHz).
- **Speed:** table below.

## Installation

RLR-Audio-Propagation alone is enough; Habitat-Sim is not needed. Its C API builds a box with a material per face (`RLRA_SetObjectBox`), called through ctypes in `scripts/soundspaces/rlr.py`.

```
/storage/reie/.venv_custom_ssh/bin/python -m venv --copies /storage/reie/.venv_soundspaces      # Python 3.11
/storage/reie/.venv_soundspaces/bin/python -m pip install --no-cache-dir numpy==1.26.4 scipy==1.11.4 soundfile==0.14.0
git clone --depth 1 https://github.com/facebookresearch/rlr-audio-propagation.git /storage/reie/.venv_soundspaces/src/rlr-audio-propagation
```

Commit `4fd446b4abb5c71fb7a232a083bbddd65f25fc6f` (2022-11-01). The library is a Linux x64 binary under CC-BY-NC. The project venv was not changed. The engine is closed source, so the findings below come from
tests, not from its code. (The commands list what was installed; the numpy, scipy and soundfile wheels were in fact installed from local copies, because the download was slow.)

## Scene

- Box 5.705 × 5.965 × 2.5 m (HT), positions of the 685 A0/A1 ID RIRs, omnidirectional, mono.
- **Absorption:** the energy coefficients 1 − β² of each HT twin, flat over frequency. The twin generator drew the wall weights **per RIR**, not per configuration, so they are per RIR here too. gpuRIR with these
  coefficients reproduces the stored HT wavs of the 50 control RIRs (max difference 3.1e-05).
- 48 kHz, 4 bands (engine default), 50 000 listener rays and 3 000 source rays, resampled to 16 kHz, cut to the twin's length, peak-normalised.

## What had to be set (all before any model result)

| engine behaviour, from tests with one reflecting wall | setting |
|---|---|
| Absorption is an energy fraction: rendered energy ∝ 1 − a (the header says "pressure") | 1 − β² used directly |
| The listener is a 0.1 m sphere by default, so sound arrives 0.29 ms early | radius 0.01 m |
| Reflections at 339.5 m/s | indirect geometry scaled by 339.5/343 |
| The first reflection has π times (5 dB) the physical energy relative to the direct sound, for specular and Lambertian walls alike | indirect part rendered separately, scaled by 1/√π |

The last one is a judgement call: it is right for the first reflections and too low for the late part (next section). SS2 therefore also reports every setting with the engine's own level ("nocal").

## Control: 50 RIRs, scattering 0, diffraction off

Spread over the 14 array × source cells and the 11 configurations. Single arrivals are read from renders in which only one surface reflects, in both simulators.

Gate: 0 of 50 RIRs have a direct or first-order arrival off by more than 0.25 ms (limit 10 %): **PASS**.

| arrival | median difference (ms) | largest abs. difference (ms) | median level difference (dB) | 5-95 % (dB) |
|---|---|---|---|---|
| direct | -0.055 | 0.070 | – | – |
| x min | +0.066 | 0.109 | -0.0 | -0.9 to +0.6 |
| x max | +0.070 | 0.156 | -0.1 | -3.5 to +0.9 |
| y min | +0.031 | 0.117 | -0.1 | -1.5 to +0.4 |
| y max | +0.062 | 0.109 | -0.2 | -1.9 to +0.5 |
| z min | +0.070 | 0.102 | -0.2 | -0.9 to +0.3 |
| z max | +0.082 | 0.117 | -0.3 | -1.5 to +0.3 |

| quantity | HT twin, median | SoundSpaces, median | difference, median | 5-95 % |
|---|---|---|---|---|
| RT60 from T20 (s) | 0.221 | 0.151 | -0.067 | -0.314 to -0.024 |
| energy 0.5-5 ms re direct (dB) | -0.2 | -0.9 | -1.0 | -3.7 to +0.0 |
| energy 5-50 ms re direct (dB) | 3.3 | 1.4 | -1.9 | -3.7 to -0.9 |
| same, above 4 kHz: 0.5-5 ms (dB) | -0.7 | -0.8 | -0.7 | -4.9 to +2.2 |
| same, above 4 kHz: 5-50 ms (dB) | 2.7 | 0.7 | -2.2 | -4.5 to -0.7 |
| decay curve at 20 ms, SoundSpaces - twin (dB, n = 50) | – | – | -2.4 | -3.0 to -1.1 |
| decay curve at 20 ms, SoundSpaces - image energies (dB, n = 50) | – | – | -2.1 | -2.8 to -1.2 |
| decay curve at 50 ms, SoundSpaces - twin (dB, n = 50) | – | – | -4.4 | -6.5 to -1.9 |
| decay curve at 50 ms, SoundSpaces - image energies (dB, n = 50) | – | – | -3.9 | -6.4 to -1.9 |
| decay curve at 100 ms, SoundSpaces - twin (dB, n = 50) | – | – | -8.8 | -13.9 to -3.0 |
| decay curve at 100 ms, SoundSpaces - image energies (dB, n = 50) | – | – | -8.1 | -13.5 to -2.8 |
| RT60 against the image energies (s) | 0.222 (images) | 0.151 | -0.060 | -0.282 to -0.027 |
| RT60 above 1 kHz (s) | 0.223 | 0.151 | -0.074 | -0.347 to -0.022 |

### Before the speed correction

Gate: 50 of 50 RIRs have a direct or first-order arrival off by more than 0.25 ms (limit 10 %): **BLOCKED**.

| arrival | median difference (ms) | largest abs. difference (ms) | median level difference (dB) | 5-95 % (dB) |
|---|---|---|---|---|
| direct | -0.055 | 0.070 | – | – |
| x min | +0.250 | 0.359 | -0.0 | -1.0 to +0.5 |
| x max | +0.258 | 0.359 | -0.0 | -2.8 to +0.5 |
| y min | +0.156 | 0.180 | -0.0 | -1.5 to +0.4 |
| y max | +0.309 | 0.367 | -0.1 | -1.7 to +0.5 |
| z min | +0.180 | 0.227 | -0.2 | -0.8 to +0.3 |
| z max | +0.203 | 0.227 | -0.2 | -1.6 to +0.3 |

| quantity | HT twin, median | SoundSpaces, median | difference, median | 5-95 % |
|---|---|---|---|---|
| RT60 from T20 (s) | 0.221 | 0.151 | -0.068 | -0.309 to -0.026 |
| energy 0.5-5 ms re direct (dB) | -0.2 | -1.0 | -1.1 | -5.3 to -0.1 |
| energy 5-50 ms re direct (dB) | 3.3 | 1.8 | -1.9 | -3.7 to -0.8 |
| same, above 4 kHz: 0.5-5 ms (dB) | -0.7 | -0.8 | -0.6 | -7.1 to +2.1 |
| same, above 4 kHz: 5-50 ms (dB) | 2.7 | 1.4 | -2.3 | -4.2 to -0.8 |
| decay curve at 20 ms, SoundSpaces - twin (dB, n = 50) | – | – | -2.1 | -3.0 to -1.1 |
| decay curve at 20 ms, SoundSpaces - image energies (dB, n = 50) | – | – | -1.9 | -2.6 to -1.0 |
| decay curve at 50 ms, SoundSpaces - twin (dB, n = 50) | – | – | -4.1 | -6.0 to -1.9 |
| decay curve at 50 ms, SoundSpaces - image energies (dB, n = 50) | – | – | -3.7 | -6.0 to -1.8 |
| decay curve at 100 ms, SoundSpaces - twin (dB, n = 50) | – | – | -8.5 | -13.7 to -2.9 |
| decay curve at 100 ms, SoundSpaces - image energies (dB, n = 50) | – | – | -7.8 | -12.9 to -2.7 |
| RT60 against the image energies (s) | 0.222 (images) | 0.151 | -0.056 | -0.277 to -0.028 |
| RT60 above 1 kHz (s) | 0.223 | 0.153 | -0.073 | -0.341 to -0.025 |

### Energy

- **Single reflections agree** (median within 0.3 dB of gpuRIR for every surface, after the π scaling).
- **Later energy does not.** The decay is faster than in the twins, and also faster than the plain sum of image-source energies, so this is not interference in gpuRIR.
- In a lossless room (absorption 0) the scaled energy is about 0.7 of the image-source sum in 0–20 ms, 0.37 in 20–50 ms and 0.25 in 100–200 ms (6 positions). It does not depend on the ray count (5 000–300 000) or
  the listener radius. So the engine itself loses energy with reflection order and time; why is not known.
- At its own level the engine is the other way round: first reflections about 5 dB too strong, late energy about right at first.

## Speed

scene dEchorate_000000/A0_M00/S0, RT60 0.2 s, length 0.20 s, scattering 0.3, diffraction on; load average 43 of 96 threads. Each RIR needs two renders (direct, indirect). The host is shared, so the all-thread numbers are a lower bound.

| setting | threads | speed |
|---|---|---|
| high speed (500 / 200 rays, SoundSpaces code) | 1 | 12.07 RIR/s (49 timed, each = direct + indirect render) |
| high speed (500 / 200 rays, SoundSpaces code) | 96 | 25.07 RIR/s (101 timed, each = direct + indirect render) |
| engine default (5000 / 200) | 1 | 1.51 RIR/s (7 timed, each = direct + indirect render) |
| engine default (5000 / 200) | 96 | 9.48 RIR/s (38 timed, each = direct + indirect render) |
| used here (50000 / 3000) | 1 | 0.15 RIR/s (2 timed, each = direct + indirect render) |
| used here (50000 / 3000) | 96 | 1.31 RIR/s (6 timed, each = direct + indirect render) |

All 685 RIRs at one setting took 101–140 s with 12 processes × 4 threads.

## Reproduce

`scripts/soundspaces/geom.py` (project venv), `render.py s00 surfaces` (SoundSpaces venv), `control.py` (project venv), `render.py speed`. Per-RIR values: `SS1/control.csv`. Data: `/storage/reie/data/soundspaces/`; the renders
before the speed correction are in `uncorrected_speed/`.
