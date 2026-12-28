#!/usr/bin/env python3
"""Assemble reports/soundspaces/SS1.md from the control tables and the speed log."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R = REPO / "reports/soundspaces"
ctl, unc = (R / "SS1/control.md").read_text(), (R / "SS1/uncorrected/control.md").read_text()
speed = Path("/storage/reie/experiments/soundspaces/speed.txt").read_text().strip().splitlines()
rows = [x.split("; ") for x in speed if "RIR/s" in x]
head = [x for x in speed if x.startswith("scene")][0]
sp = "| setting | threads | speed |\n|---|---|---|\n" + "\n".join(f"| {a} | {b.replace(' threads', '')} | {c} |" for a, b, c in rows)
(R / "SS1.md").write_text(f"""# SS1: SoundSpaces 2.0 feasibility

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

{ctl}
### Before the speed correction

{unc}
### Energy

- **Single reflections agree** (median within 0.3 dB of gpuRIR for every surface, after the π scaling).
- **Later energy does not.** The decay is faster than in the twins, and also faster than the plain sum of image-source energies, so this is not interference in gpuRIR.
- In a lossless room (absorption 0) the scaled energy is about 0.7 of the image-source sum in 0–20 ms, 0.37 in 20–50 ms and 0.25 in 100–200 ms (6 positions). It does not depend on the ray count (5 000–300 000) or
  the listener radius. So the engine itself loses energy with reflection order and time; why is not known.
- At its own level the engine is the other way round: first reflections about 5 dB too strong, late energy about right at first.

## Speed

{head}. Each RIR needs two renders (direct, indirect). The host is shared, so the all-thread numbers are a lower bound.

{sp}

All 685 RIRs at one setting took 101–140 s with 12 processes × 4 threads.

## Reproduce

`scripts/soundspaces/geom.py` (project venv), `render.py s00 surfaces` (SoundSpaces venv), `control.py` (project venv), `render.py speed`. Per-RIR values: `SS1/control.csv`. Data: `/storage/reie/data/soundspaces/`; the renders
before the speed correction are in `uncorrected_speed/`.
""")
print((R / "SS1.md").read_text()[:1500])
