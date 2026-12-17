# ID-distill stage 1c: position shifts and clamped zero-shot

Plan: `EXPERIMENTS_ID_DISTILL.md`, sections 1c.1 and 1c.2. Evaluation only, no training. Locked `best.tar` throughout.

## Readings (fixed in advance)

| failing cell | unshifted: median raw error | bad shifts with d ≥ 0.25 m | reading |
|---|---|---|---|
| A0 × S8 (A0_M02) | 14.7° (not bad) | 7 of 10 | **NOT REPRODUCED** (reading stops here) |
| A1 × S8 (A1_M07) | 166.2° (bad) | 7 of 10 (70 %) | **MIXED** |
| A0 × S1 (A0_M02) | 105.1° (bad) | 10 of 14 (71 %) | **MIXED** |
| *control* A0 × S2 (A0_M02) | 5.3° | 0 of 14 | no bad position |
| *control* A1 × S3 (A1_M07) | 1.6° | 0 of 15 | no bad position |

Bad = median raw error above 60° over 90 clips (9 rooms × 10 clips). The controls have no bad position at any shift (0 of 45).

**In short:** the failures are not single unlucky positions. Most neighbouring positions fail too, while the control cells never do. Both reproduced cells sit just below the 75 % limit for "region", and shifts in some
directions fix them completely.

## 1. Position-shift test (1c.1)

Simulated rooms with the dEchorate plan and height 2.5 m, RT60 0.2 / 0.4 / 0.6 s × absorption seeds 1–3, twin generator. SNR 20 dB, seed 42, 10 clips per RIR, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`.

- **A1 × S8: flips.** Unshifted, the model fails in all nine rooms (162–169°). The folded error is small (6.2°), so it mirrors the angle. Moving the source 0.25–0.5 m further from the microphone along the wall (−x) fixes it (11–12°);
  moving the microphone away (+x) does not (119–123°).
- **A0 × S1: not flips.** The median prediction is 119° for a true angle of 13.9°. The error is the same in all nine rooms (102–107°), so it depends on the positions, not on RT60 or absorption. Moving the source by −0.25 m or ±0.5 m along
  x, or the microphone by −0.5 m along y, brings it to 2–6°.
- **A0 × S8: unstable.** Two of the nine unshifted rooms give 167–169°, the others 8–16°, and the flip rate is 0.41. Shifts of 0.1 m already switch it: 4 of 6 are bad. The "not reproduced" reading therefore does not mean the position is safe.
  On the stage 1b HT twins this microphone has a median error above 60° in 5 of its 11 RIRs; M00 fails in 7 of 8, M01 in 5 of 11.
- **Dropped shifts** (rules R2–R10 of stage 1): 8 of 24 for each S8 cell, 2 for A0 × S1, 2 for A0 × S2, 1 for A1 × S3. For S8 they are the shifts that put the source behind the microphone (−y for the source, +y for the microphone; R6, partly R3)
  and one 0.5 m shift each that takes the elevation above 35° (R9).

![A1 S8](stage1c/shift_A1xS8.png)
![A0 S1](stage1c/shift_A0xS1.png)
![A0 S8](stage1c/shift_A0xS8.png)

Controls: `stage1c/shift_A0xS2.png`, `stage1c/shift_A1xS3.png`. All positions with folded error and flip rate: `stage1c/shift.md`, `stage1c/shift_positions.csv`.

## 2. Clamped metadata on the measured RIRs (1c.2, descriptive)

685 measured dEchorate ID RIRs, 20 clips per RIR, SNR 20 dB, seed 42; the same clips as in stage 1. Each cell: original metadata (stage 1) / clamped.

| set | RIRs | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | order accuracy |
|---|---|---|---|---|---|---|---|
| all ID | 685 | 79.1 / 81.1 | 40.6 / 40.3 | 0.95 / 0.95 | 0.72 / 0.71 | +0.06 / +0.03 | 0.51 / 0.49 |
| A0 | 330 | 78.3 / 80.6 | 41.7 / 41.3 | 0.88 / 0.88 | 0.69 / 0.68 | +0.12 / +0.07 | 0.52 / 0.50 |
| A1 | 355 | 79.8 / 81.5 | 39.6 / 39.3 | 1.01 / 1.01 | 0.75 / 0.75 | +0.02 / −0.01 | 0.50 / 0.49 |

- **Clamping does not help the locked model on measured RIRs**; raw error is 2° higher overall. On the twins, in-range rooms helped by 10° (stage 1b), but there the room itself was changed, not only the metadata.
- **Most of the change is one configuration:** 000000 (RT60 0.14 s) goes from 73.6° to 93.5°. The other ten change by −2.0° to +4.4°.
- By cell, A0 × S1 (109.6° → 124.5°) and A1 × S0 (90.5° → 99.2°) get worse; the other twelve change by at most 4.4°.

Per array × source and per configuration: `stage1c/clamped.md`.

## Reproduce

`scripts/id_distill/shift_test.py build | run`, `scripts/id_distill/stage1c_tables.py shift clamped`. Outputs: `/storage/reie/experiments/id-distill/stage1c/`.
