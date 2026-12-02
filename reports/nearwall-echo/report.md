# Near-wall echo test

**Verdict: REFUTED** (by the rule fixed in advance: E3 and 2c at −40 dB both below 0.15). Removing the near-wall
echo does not produce the collapse: twin with echo removed (E3) has edge fraction 0.03; synthetic RIRs with the
echo at −40 dB have 0.06 (base rate of true angles 0.09). Raising the measured echo to the twin's level (E1)
leaves the collapse unchanged (0.67 vs 0.66). **The direct pulse alone (E4) matters little:** replacing it with
the twin's lowers the edge fraction only from 0.66 to 0.62.

Evaluation and signal processing only: locked model `best.tar` (epoch 40), no training, no data tree changed in
place. Ran alongside twin-adapt phase 3. Code: `scripts/nearwall_echo/nearwall_echo.py`, `run_all.sh`, branch
`twin-adapt`, commit **e175b72**.

## Verdict criteria (clean group; dEchorate rows without S8)

| item | value | needed for "confirmed" | met |
|---|---|---|---|
| 1. E3 (twin, echo removed) edge fraction | 0.03 | ≥ 0.40 | no |
| 2. E1 (measured, echo raised) edge vs half of unedited measured | 0.67 vs 0.66 → limit 0.33 | ≤ 0.33 | no |
| 3. E1-control within 0.10 of unedited measured | 0.61 vs 0.66 | within 0.10 | yes |
| 4a. 2c −40 dB edge fraction | 0.06 | ≥ 0.40 | no |
| 4b. 2c unedited reference near the base rate | 0.09 vs base rate 0.09 | near | yes |
| 4c. 2c control within 0.10 of reference | 0.09 vs 0.09 | within 0.10 | yes |
| Refutation: E3 < 0.15 **and** 2c −40 dB < 0.15 | 0.03 and 0.06 | | **yes** |

## Definitions used

As specified. Echo delay τ from the rotated geometry with the mic mirrored across y = 0; echo peak t_e = abs-max
within ±0.25 ms of direct peak + τ (direct peak = abs-max, as in phase 0); level a = |h(t_e)| / |h(t_direct)|;
echo window t_e ± 0.3 ms with 0.1 ms raised-cosine edges; gain multiplies by 1 + (g − 1)·w. Groups: overlapping if
τ < 0.6 ms or another first-order reflection within ±0.4 ms of the echo; only the clean group is edited.
Speed of sound 345.844 m/s for dEchorate (measured and twin, as specified) and **343 m/s for the synthetic corpus**
(the value gpuRIR simulated it with; the location window is ±0.25 ms either way). E1 gains a_t / a_m were clipped
at ±20 dB for 15 clean RIRs. E1-control used +2.5 ms (or +3.5 ms when a first-order reflection was predicted
within ±0.5 ms). E4/E5 apply to clean RIRs with τ ≥ 1.0 ms, which is all 572 clean RIRs (τ ≥ 2.18 ms everywhere).
Reference rows *measured* and *twin* reuse phase 0's predictions (same model, same protocol); unedited RIRs inside
the edited trees were re-evaluated, and their per-RIR-median values differ from phase 0 by up to 0.5° (evaluation
noise; clip-level identical).

**Near wall:** on both arrays the nearest wall is x0 in the original frame = the **west** wall, digit **3** of the
6-digit room code (floor, ceiling, west, south, east, north; code 020002 read as 010001).
A0: 363 RIRs, A1: 385 RIRs. Reflective near wall: 220 clean RIRs without S8; absorbent: 264.

**Groups:** clean 572, overlapping 176 (all overlapping because of another reflection within ±0.4 ms; none has
τ < 0.6 ms). τ over all 748: median 4.29 ms, quartiles 3.12–4.75 ms, range 2.18–5.99 ms.

## Part 1 — edits on dEchorate A0/A1 (all 748 RIRs; only clean RIRs edited)

*clip* = clip-level MAE over 20 clips per RIR; *RIR* = MAE of the per-RIR median; edge fraction and r(angle) from per-RIR medians. S8 has no overlapping RIRs, so the overlapping rows are identical with and without S8.

| condition | group | subset | n RIRs | raw clip | raw RIR | folded clip | folded RIR | dist clip (m) | edge | r(angle) |
|---|---|---|---|---|---|---|---|---|---|---|
| measured | clean | all | 572 | 79.7 | 79.2 | 41.5 | 40.8 | 0.987 | 0.66 | -0.08 |
| measured | clean | without S8 | 484 | 66.1 | 64.4 | 47.8 | 46.7 | 1.066 | 0.66 | +0.30 |
| measured | overlapping | all | 176 | 79.2 | 75.6 | 34.3 | 32.9 | 0.860 | 0.78 | +0.02 |
| measured | overlapping | without S8 | 176 | 79.2 | 75.6 | 34.3 | 32.9 | 0.860 | 0.78 | +0.02 |
| E1 | clean | all | 572 | 82.0 | 82.2 | 40.9 | 40.6 | 1.033 | 0.67 | -0.13 |
| E1 | clean | without S8 | 484 | 68.5 | 68.0 | 47.1 | 46.5 | 1.124 | 0.67 | +0.21 |
| E1 | overlapping | all | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E1 | overlapping | without S8 | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E1-fixed | clean | all | 572 | 83.9 | 85.0 | 41.3 | 41.6 | 1.029 | 0.69 | -0.17 |
| E1-fixed | clean | without S8 | 484 | 69.7 | 70.1 | 47.7 | 47.9 | 1.121 | 0.69 | +0.19 |
| E1-fixed | overlapping | all | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E1-fixed | overlapping | without S8 | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E1-control | clean | all | 572 | 79.3 | 79.3 | 40.2 | 39.1 | 0.998 | 0.61 | -0.10 |
| E1-control | clean | without S8 | 484 | 66.7 | 65.8 | 46.0 | 44.7 | 1.071 | 0.61 | +0.22 |
| E1-control | overlapping | all | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E1-control | overlapping | without S8 | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E4 | clean | all | 572 | 76.5 | 75.3 | 40.8 | 40.4 | 0.987 | 0.61 | +0.01 |
| E4 | clean | without S8 | 484 | 64.5 | 62.8 | 46.5 | 46.0 | 1.019 | 0.62 | +0.36 |
| E4 | overlapping | all | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E4 | overlapping | without S8 | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E5 | clean | all | 572 | 78.5 | 77.5 | 39.9 | 39.7 | 1.057 | 0.62 | -0.04 |
| E5 | clean | without S8 | 484 | 66.7 | 65.6 | 45.4 | 45.0 | 1.098 | 0.63 | +0.28 |
| E5 | overlapping | all | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| E5 | overlapping | without S8 | 176 | 79.2 | 76.1 | 34.3 | 33.3 | 0.863 | 0.79 | +0.02 |
| twin | clean | all | 572 | 44.4 | 43.4 | 17.2 | 15.9 | 0.296 | 0.03 | -0.03 |
| twin | clean | without S8 | 484 | 25.0 | 22.4 | 18.1 | 16.6 | 0.329 | 0.01 | +0.68 |
| twin | overlapping | all | 176 | 35.7 | 34.8 | 19.7 | 19.5 | 0.302 | 0.01 | +0.48 |
| twin | overlapping | without S8 | 176 | 35.7 | 34.8 | 19.7 | 19.5 | 0.302 | 0.01 | +0.48 |
| E2 | clean | all | 572 | 44.4 | 42.2 | 19.6 | 18.1 | 0.298 | 0.03 | +0.07 |
| E2 | clean | without S8 | 484 | 27.4 | 23.7 | 20.1 | 18.0 | 0.333 | 0.02 | +0.68 |
| E2 | overlapping | all | 176 | 35.7 | 34.8 | 19.7 | 19.5 | 0.301 | 0.01 | +0.48 |
| E2 | overlapping | without S8 | 176 | 35.7 | 34.8 | 19.7 | 19.5 | 0.301 | 0.01 | +0.48 |
| E3 | clean | all | 572 | 40.9 | 37.9 | 24.0 | 22.9 | 0.321 | 0.03 | +0.32 |
| E3 | clean | without S8 | 484 | 29.7 | 26.0 | 22.0 | 19.9 | 0.359 | 0.03 | +0.66 |
| E3 | overlapping | all | 176 | 35.7 | 34.8 | 19.7 | 19.5 | 0.301 | 0.01 | +0.48 |
| E3 | overlapping | without S8 | 176 | 35.7 | 34.8 | 19.7 | 19.5 | 0.301 | 0.01 | +0.48 |

### E4/E5 subset (clean, tau >= 1 ms, without S8)
| condition | group | subset | n RIRs | raw clip | raw RIR | folded clip | folded RIR | dist clip (m) | edge | r(angle) |
|---|---|---|---|---|---|---|---|---|---|---|
| measured | clean tau>=1ms | without S8 | 484 | 66.1 | 64.4 | 47.8 | 46.7 | 1.066 | 0.66 | +0.30 |
| E1 | clean tau>=1ms | without S8 | 484 | 68.5 | 68.0 | 47.1 | 46.5 | 1.124 | 0.67 | +0.21 |
| E4 | clean tau>=1ms | without S8 | 484 | 64.5 | 62.8 | 46.5 | 46.0 | 1.019 | 0.62 | +0.36 |
| E5 | clean tau>=1ms | without S8 | 484 | 66.7 | 65.6 | 45.4 | 45.0 | 1.098 | 0.63 | +0.28 |
| twin | clean tau>=1ms | without S8 | 484 | 25.0 | 22.4 | 18.1 | 16.6 | 0.329 | 0.01 | +0.68 |

### Per source (clean group; raw clip / edge)
| condition | S0 raw / edge | S1 raw / edge | S2 raw / edge | S3 raw / edge | S6 raw / edge | S7 raw / edge | S8 raw / edge |
|---|---|---|---|---|---|---|---|
| measured | 46.9 / 0.55 | 58.9 / 0.83 | 78.9 / 0.75 | 79.0 / 0.76 | 60.0 / 0.55 | 55.1 / 0.48 | 154.5 / 0.66 |
| E1 | 45.8 / 0.55 | 59.4 / 0.83 | 82.4 / 0.71 | 83.6 / 0.74 | 61.6 / 0.60 | 57.5 / 0.50 | 156.3 / 0.68 |
| E1-fixed | 45.5 / 0.55 | 62.9 / 0.87 | 81.5 / 0.75 | 86.5 / 0.78 | 63.3 / 0.59 | 57.3 / 0.53 | 162.1 / 0.70 |
| E1-control | 45.6 / 0.45 | 55.4 / 0.77 | 80.1 / 0.65 | 80.8 / 0.70 | 58.1 / 0.49 | 60.7 / 0.47 | 148.6 / 0.61 |
| E4 | 39.5 / 0.23 | 51.2 / 0.66 | 78.8 / 0.69 | 75.9 / 0.72 | 61.3 / 0.59 | 56.7 / 0.55 | 142.3 / 0.57 |
| E5 | 38.2 / 0.27 | 54.6 / 0.75 | 82.3 / 0.65 | 77.6 / 0.66 | 62.2 / 0.61 | 59.1 / 0.58 | 143.3 / 0.58 |
| twin | 39.7 / 0.00 | 34.4 / 0.00 | 28.1 / 0.05 | 18.5 / 0.01 | 20.1 / 0.00 | 21.4 / 0.00 | 151.2 / 0.12 |
| E2 | 52.7 / 0.00 | 36.1 / 0.00 | 31.1 / 0.06 | 20.6 / 0.03 | 21.9 / 0.00 | 21.7 / 0.00 | 138.0 / 0.11 |
| E3 | 54.6 / 0.00 | 36.4 / 0.00 | 33.9 / 0.07 | 22.8 / 0.06 | 26.6 / 0.01 | 22.5 / 0.01 | 102.8 / 0.00 |

### Near wall reflective vs absorbent (clean, without S8)
| condition | near wall reflective: n / raw clip / edge | near wall absorbent: n / raw clip / edge |
|---|---|---|
| measured | 220 / 63.3 / 0.42 | 264 / 68.4 / 0.87 |
| E1 | 220 / 65.4 / 0.43 | 264 / 71.1 / 0.86 |
| E1-fixed | 220 / 68.0 / 0.47 | 264 / 71.1 / 0.88 |
| E1-control | 220 / 65.1 / 0.36 | 264 / 68.0 / 0.81 |
| E4 | 220 / 64.3 / 0.35 | 264 / 64.7 / 0.84 |
| E5 | 220 / 64.7 / 0.38 | 264 / 68.3 / 0.84 |
| twin | 220 / 21.1 / 0.00 | 264 / 28.3 / 0.02 |
| E2 | 220 / 23.1 / 0.00 | 264 / 31.0 / 0.04 |
| E3 | 220 / 25.1 / 0.00 | 264 / 33.4 / 0.06 |

### Echo levels (clean group)
| subset | n | a_m median [q25, q75] | a_t | a_m / a_t |
|---|---|---|---|---|
| clean, all | 572 | 0.251 [0.143, 0.377] | 0.410 [0.327, 0.508] | 0.604 [0.359, 0.955] |
| clean, near wall reflective | 260 | 0.361 [0.218, 0.522] | 0.452 [0.381, 0.539] | 0.793 [0.453, 1.108] |
| clean, near wall absorbent | 312 | 0.208 [0.103, 0.276] | 0.372 [0.300, 0.458] | 0.526 [0.316, 0.788] |

tau (ms), all 748: median 4.29, q25 3.12, q75 4.75, min 2.18, max 5.99; clean 572, overlapping 176 (tau < 0.6 ms: 0); E1 gain clipped at +-20 dB for 15 clean RIRs.

Near wall per array: A0: nearest wall x0 = original west wall (room-code digit 3 of 6), 363 RIRs; A1: nearest wall x0 = original west wall (room-code digit 3 of 6), 385 RIRs


### What part 1 shows

- The measured echo is weaker than the twin's (median ratio 0.60; 0.53 with an absorbent near wall, 0.79 with a
  reflective one), as T0.3a found. But putting it at the twin's level (E1) or +6 dB (E1-fixed) does not reduce the
  collapse (edge 0.67, 0.69 vs 0.66) and slightly increases the raw error.
- Taking the echo away from the twin (E2: to the measured level; E3: −40 dB) keeps the twin's behaviour: edge
  0.02 / 0.03, raw error +2.4° / +4.7°.
- The absorbent-near-wall collapse (edge 0.87 vs 0.42 reflective) stays after every edit of the echo or the direct
  pulse (0.81–0.88), so it is not carried by the echo amplitude at t_e.
- E4 (twin direct pulse) helps S0 most (edge 0.55 → 0.23) and moves the overall edge fraction 0.66 → 0.62.

## Part 2 — the same question in simulation

### 2a. Echo levels: training vs measured

![echo level histogram](part2a_echo_level_hist.png)

| set | n | p1 | p5 | p25 | p50 | p75 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|
| train (clean) | 3655 | 0.014 | 0.175 | 0.403 | 0.559 | 0.702 | 0.871 | 0.950 |
| test (clean) | 3609 | 0.018 | 0.165 | 0.403 | 0.558 | 0.700 | 0.867 | 0.955 |
| measured dEchorate (clean) | 572 | 0.040 | 0.065 | 0.143 | 0.251 | 0.377 | 0.642 | 0.908 |
| twin (clean) | 572 | 0.108 | 0.217 | 0.327 | 0.410 | 0.508 | 0.681 | 0.795 |

measured clean RIRs below the training 1st percentile (0.014): 0.00; below the 5th (0.175): 0.30. (All training RIRs incl. overlapping: p1 0.013, p5 0.167.)

### 2b. Locked-model errors by echo level and delay (cached round-2 synthetic test set)
(cache order check: 1.0000 of cached angle labels equal the labels of the basename-sorted test list)

Binned by echo level a (5 quantile bins, all 5000 test RIRs, one clip each):

| bin | n | raw MAE | folded MAE | edge (pred) | edge (true angles, base rate) |
|---|---|---|---|---|---|
| (0.00066, 0.364] | 1000 | 25.5 | 13.0 | 0.10 | 0.12 |
| (0.364, 0.51] | 1000 | 19.4 | 10.8 | 0.07 | 0.08 |
| (0.51, 0.628] | 1000 | 18.4 | 9.8 | 0.09 | 0.08 |
| (0.628, 0.752] | 1000 | 17.4 | 9.9 | 0.11 | 0.10 |
| (0.752, 1.0] | 1000 | 17.2 | 8.5 | 0.18 | 0.19 |

Binned by delay tau (ms) (5 quantile bins, all 5000 test RIRs, one clip each):

| bin | n | raw MAE | folded MAE | edge (pred) | edge (true angles, base rate) |
|---|---|---|---|---|---|
| (0.0954, 1.397] | 1000 | 19.6 | 8.0 | 0.29 | 0.31 |
| (1.397, 2.229] | 1000 | 18.2 | 9.9 | 0.10 | 0.11 |
| (2.229, 3.143] | 1000 | 17.9 | 9.9 | 0.07 | 0.08 |
| (3.143, 4.317] | 1000 | 20.4 | 10.9 | 0.05 | 0.05 |
| (4.317, 6.391] | 1000 | 21.7 | 13.1 | 0.04 | 0.02 |

### 2c. Echo removed in simulation (first 1000 clean test RIRs, round-2 protocol)
| condition | n | raw MAE | folded MAE | dist MAE (m) | edge | edge base rate | r(angle) |
|---|---|---|---|---|---|---|---|
| unedited (reference) | 1000 | 19.6 | 11.1 | 0.237 | 0.09 | 0.09 | +0.75 |
| echo −6 dB | 1000 | 22.7 | 13.9 | 0.253 | 0.06 | 0.09 | +0.71 |
| echo −12 dB | 1000 | 25.8 | 18.0 | 0.271 | 0.06 | 0.09 | +0.67 |
| echo −40 dB | 1000 | 26.9 | 19.2 | 0.283 | 0.06 | 0.09 | +0.66 |
| control: −40 dB on shifted window | 1000 | 21.0 | 11.3 | 0.261 | 0.09 | 0.09 | +0.72 |


In simulation, weaker echoes go with larger errors (raw MAE 25.5° in the weakest fifth vs 17–19° otherwise), and
removing the echo raises the raw error 19.6 → 26.9° and the folded error 11.1 → 19.2° while the correlation stays
+0.66. The edge fraction tracks the base rate of the true angles in every bin (2b) and does not rise when the echo
is removed (2c: 0.06). So the model uses the echo, but without it, it does not fall back to 0°/180°.
30 % of measured clean RIRs have an echo level below the training corpus's 5th percentile (0 % below the 1st).

## Spot checks

![first 10 ms before/after](spotcheck_first10ms.png)

One clean RIR (the median of the clean τ ≥ 1 ms list) for E1, E1-control, E3 and E5, plus one 2c RIR at −40 dB;
first 10 ms after the direct peak, dotted line at τ.

## Execution notes

- Part 2c uses the C2 held-out lists `reie_test_speech_heldout_c2.txt` / `reie_test_noise_heldout_c2.txt`, which are
  not on this branch; they were extracted from commit `0fb6b1f` into
  `/storage/reie/experiments/nearwall-echo/c2_lists/`. Check: rebuilding the first 16 clips of the full test set
  with them reproduces the cached round-2 inputs (max |diff| 8.5e-6). Part 2b's cache-order check: 100 % of the
  cached angle labels match the basename-sorted test list.
- 2c edited copies get a localization CSV with their own paths, so their labels are the originals'.
- The first report run failed on a pandas name clash (column `gt`); fixed, no numbers affected.

## Exact commands

```
python scripts/nearwall_echo/nearwall_echo.py part1-build
python scripts/nearwall_echo/nearwall_echo.py part1-eval --conds E1 E1-fixed E1-control E4 E5 E2 E3
python scripts/nearwall_echo/nearwall_echo.py part2a
python scripts/nearwall_echo/nearwall_echo.py part2b
python scripts/nearwall_echo/nearwall_echo.py part2c-build
python scripts/nearwall_echo/nearwall_echo.py part2c-eval
python scripts/nearwall_echo/nearwall_echo.py report
python scripts/nearwall_echo/nearwall_echo.py spotcheck
```
(Python = `/storage/reie/.venv_custom_ssh/bin/python`, from the repo root; driver `scripts/nearwall_echo/run_all.sh`.)
Per-RIR predictions: `/storage/reie/experiments/nearwall-echo/evals/<condition>/per_entry_preds.csv`; per-RIR echo
table `rir_table.csv`; synthetic `part2a_synthetic_echo.csv`, `part2b_preds.csv`, `part2c/preds_*.csv`.

## Not done

Nothing. Per the plan, no training follows from this item without the author's go-ahead.
