#!/usr/bin/env python3
"""Assemble reports/soundspaces/SS2.md from SS2/tables.md (written by ss2.py report) and the fixed text below. Optional argument: text on the extra rows."""
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports/soundspaces"
t = (R / "SS2/tables.md").read_text().split("\n", 2)[2]
main, rest = t.split("\nRaw error (°) per array", 1)
extra = Path(sys.argv[1]).read_text().strip() if len(sys.argv) > 1 else "The four extra rows (the engine's own reflection level) are still being evaluated."
(R / "SS2.md").write_text(f"""# SS2: does the locked model fail on SoundSpaces twins as on the measured RIRs?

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

{main.strip()}

- **Units correct** are E1's 12 units (fold × array, both held-out sources in the right order at most microphone positions). A single array × source cell, as the plan words it, has no order to judge.
- **Check:** the twin and measured rows were rerun here and give the stored stage 1b / 1c predictions (99.96 % and 100 % identical clips). The 21.5° quoted in the plan is the HT twin without S8.
- **Without S8** (extra): twin 21.5°, measured 71.2°, c = 0 / 0.1 / 0.3 / 0.6: 55.9 / 54.3 / 46.6 / 40.0°, so f = 0.69 / 0.66 / 0.51 / 0.37. Same picture.
- **Extra rows.** {extra}

## Per cell

Raw error (°) per array{rest.split(chr(10) + 'Energy after')[0].rstrip()}

At c = 0.1 the error moves toward the measured one in 13 of 14 cells (all but A1 × S6). It already does so at c = 0, so this is the engine, not scattering.

## Signal check (no model)

Energy after{rest.split(chr(10) + 'Energy after')[1].rstrip()} Scattering 0 and 0.1 are equally close (0.6 dB), the HT twin is at 1.4 dB. Direct sound = ±0.5 ms around the known direct sample; "0–5 ms" starts 0.5 ms after it.

The energies are not what separates the rows: the setting closest to the measured energies is not one where scattering does the work, and more scattering moves away from the measured RIRs.

## Reproduce

`scripts/soundspaces/render.py s00 s01 s03 s06` (SoundSpaces venv), `ss2.py run <rows>`, `ss2.py report`, `ss2_report.py reports/soundspaces/SS2/extra_rows.txt` (project venv). Predictions: `/storage/reie/experiments/soundspaces/ss2/`. Metrics: `SS2/metrics.json`.
""")
