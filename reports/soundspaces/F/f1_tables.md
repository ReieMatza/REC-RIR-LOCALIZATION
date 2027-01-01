- **Reading, F-mix against F-ctrl on the measured 685 RIRs: NO.** Raw angle error 78.6° against 75.6° (-3.0° lower; 95 % interval over microphone positions -4.3 to -1.7); edge fraction 0.56 against 0.64. Helps needs ≥ 10° and at most half the edge fraction; partial ≥ 5°.
- **Guard: PASSED.** Synthetic angle error of F-mix 17.90° (limit 21.56°).

## Table

| RIRs | model | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | units correct (of 12) |
|---|---|---|---|---|---|---|---|
| measured, 685 ID RIRs, clamped metadata | locked | 81.1 | 40.3 | 0.95 | 0.71 | +0.03 | 3 |
|  | F-ctrl | 75.6 | 35.7 | 0.98 | 0.64 | +0.04 | 3 |
|  | F-mix | 78.6 | 31.8 | 1.00 | 0.56 | +0.04 | 4 |
| HT twins, same RIRs | locked | 32.2 | 14.0 | 0.24 | 0.04 | +0.34 | 11 |
|  | F-ctrl | 26.1 | 12.6 | 0.25 | 0.02 | +0.44 | 11 |
|  | F-mix | 28.0 | 12.4 | 0.29 | 0.00 | +0.39 | 11 |
| SoundSpaces (W1, RT60-matched), scattering 0 | locked | 57.4 | 29.2 | 0.44 | 0.14 | +0.08 | 8 |
|  | F-ctrl | 52.2 | 25.3 | 0.46 | 0.06 | +0.08 | 8 |
|  | F-mix | 42.4 | 18.7 | 0.22 | 0.12 | +0.30 | 10 |
| SoundSpaces (W1, RT60-matched), scattering 0.3 | locked | 51.4 | 23.8 | 0.46 | 0.06 | +0.06 | 8 |
|  | F-ctrl | 48.6 | 22.0 | 0.46 | 0.07 | -0.02 | 8 |
|  | F-mix | 42.8 | 17.6 | 0.22 | 0.10 | +0.16 | 11 |
| measured, standard 748-RIR protocol (reference) | locked | 79.6 | 39.8 | 0.96 | 0.69 | +0.02 | – |
|  | F-ctrl | 73.1 | 35.2 | 1.00 | 0.62 | +0.06 | – |
|  | F-mix | 76.6 | 30.5 | 1.01 | 0.54 | +0.05 | – |
| synthetic test, 5 000 clips | locked | 19.56 | – | 0.258 | – | – | – |
|  | F-ctrl | 15.98 | – | 0.192 | – | – | – |
|  | F-mix | 17.90 | – | 0.211 | – | – | – |

## Validation during training (locked validation list, 1 536 clips; logged only)

| step | F-ctrl angle (°) / distance (m) | F-mix angle (°) / distance (m) |
|---|---|---|
| 0 | 19.34 / 0.263 | 19.34 / 0.263 |
| 3000 | 18.87 / 0.237 | 18.75 / 0.232 |
| 6000 | 18.23 / 0.231 | 18.74 / 0.231 |
| 9000 | 17.43 / 0.222 | 18.36 / 0.234 |
| 12000 | 16.84 / 0.212 | 18.63 / 0.245 |
| 15000 | 16.89 / 0.208 | 18.29 / 0.237 |
| 18000 | 17.06 / 0.211 | 17.83 / 0.228 |
| 21000 | 16.39 / 0.197 | 17.39 / 0.215 |
| 24000 | 16.00 / 0.198 | 17.64 / 0.217 |
| 27000 | 16.37 / 0.200 | 17.08 / 0.209 |
| 30000 | 15.95 / 0.196 | 16.36 / 0.210 |
