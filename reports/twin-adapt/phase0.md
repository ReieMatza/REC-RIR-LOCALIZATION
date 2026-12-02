# Phase 0 — which time window breaks the model

**Verdict (no gate): no single window restores the model.** The first 5 ms of the measured response is the
strongest single cause of the collapse: putting just that window of the measurement into the twin raises the
edge fraction 0.02 → 0.53. But replacing it with the twin inside the measurement only lowers the edge fraction
0.69 → 0.51. The edge fraction gets below 0.25 only when the twin covers the whole first 50 ms. Measured
content confined to 5–20 ms (inside the twin) leaves the edge fraction at 0.03–0.05 but still costs 7–15° of
raw error.

Code: `scripts/twin_adapt/phase0_windows.py` (branch `twin-adapt`, built at commit `9ae3b15`; unchanged since).
Locked model `best.tar` (epoch 40), dEchorate A0/A1, all 748 measured RIRs, standard protocol (20 clips/RIR,
SNR 20 dB, seed 42, validation speech quick, train noise), FiLM normal, volume drop.

## Construction

- Both RIRs aligned on their direct peaks (abs-max), twin = uniform `exact` twin
  (`/storage/reie/data/dechorate-arr01-twin/exact`), 2 ms linear cross-fades centred on each boundary, times
  relative to the direct peak, output peak-normalised.
- **twin ≤ T**: S4's `crossfade_hybrid` unchanged (twin early, measured late; level matched just after the split).
  T = 5, 20, 50 ms reproduce S4's `hybrid_te_ml` rows exactly (73.3°, 57.8°, 49.3° raw).
- **twin in [a, b]** / **measured in [a, b]**: base RIR everywhere, window from the other; the inserted RIR gets
  one gain matching its energy to the base in the 2 ms after the inner boundary (after *a* if a > 0, after *b*
  if a = 0). **"twin in [0, 5]" therefore equals "twin ≤ 5" up to canvas offset and a global gain** (spot-checked on 4 RIRs:
  identical sample values after the direct peak, max diff 1e-16); its numbers differ from the twin ≤ 5 row only
  by evaluation noise (73.5° vs 73.3°).

## Results

*clip* = clip-level mean over 20 clips per RIR; *RIR* = mean error of the per-RIR median prediction; edge fraction
and correlation from per-RIR medians. All 748 RIRs; without S8 = 660 RIRs.

| condition | raw clip | raw RIR | folded clip | folded RIR | dist clip (m) | edge | r(angle) | without S8: raw clip | raw RIR | folded clip | dist clip (m) | edge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| measured (reference) | 79.6 | 78.4 | 39.8 | 39.0 | 0.957 | 0.69 | -0.04 | 69.6 | 67.4 | 44.2 | 1.011 | 0.70 |
| twin (reference) | 42.4 | 41.4 | 17.8 | 16.8 | 0.297 | 0.02 | +0.11 | 27.9 | 25.7 | 18.6 | 0.322 | 0.01 |
| twin ≤ 5 ms, measured after | 73.3 | 71.7 | 36.0 | 35.1 | 0.717 | 0.52 | -0.02 | 61.5 | 59.2 | 39.8 | 0.780 | 0.49 |
| twin ≤ 10 ms, measured after | 68.1 | 65.4 | 30.5 | 29.4 | 0.561 | 0.41 | -0.06 | 55.8 | 52.7 | 33.6 | 0.605 | 0.38 |
| twin ≤ 15 ms, measured after | 61.6 | 60.5 | 30.6 | 30.4 | 0.504 | 0.41 | +0.06 | 48.7 | 47.3 | 33.6 | 0.541 | 0.38 |
| twin ≤ 20 ms, measured after | 57.8 | 56.1 | 29.0 | 28.2 | 0.533 | 0.39 | +0.11 | 44.2 | 41.9 | 31.7 | 0.582 | 0.37 |
| twin ≤ 30 ms, measured after | 48.0 | 44.4 | 27.7 | 26.2 | 0.480 | 0.34 | +0.31 | 41.7 | 38.1 | 30.1 | 0.496 | 0.30 |
| twin ≤ 50 ms, measured after | 49.3 | 48.0 | 23.2 | 21.8 | 0.337 | 0.18 | +0.10 | 37.5 | 34.4 | 24.8 | 0.364 | 0.17 |
| twin in [0, 5] ms, measured elsewhere | 73.5 | 72.5 | 36.1 | 35.3 | 0.718 | 0.51 | -0.02 | 61.7 | 60.1 | 40.0 | 0.781 | 0.48 |
| twin in [5, 10] ms, measured elsewhere | 76.6 | 75.1 | 39.9 | 39.3 | 0.991 | 0.69 | +0.03 | 67.9 | 65.7 | 44.2 | 1.063 | 0.69 |
| twin in [10, 20] ms, measured elsewhere | 60.4 | 56.7 | 39.1 | 37.8 | 1.143 | 0.59 | +0.39 | 59.6 | 56.2 | 41.3 | 1.028 | 0.62 |
| twin in [5, 20] ms, measured elsewhere | 60.0 | 54.4 | 36.4 | 33.9 | 1.055 | 0.60 | +0.36 | 58.2 | 53.0 | 39.6 | 1.006 | 0.60 |
| twin in [20, 50] ms, measured elsewhere | 74.6 | 72.8 | 41.1 | 40.7 | 1.089 | 0.70 | +0.12 | 75.9 | 74.7 | 45.2 | 1.013 | 0.74 |
| measured in [0, 5] ms, twin elsewhere | 61.8 | 58.2 | 34.4 | 33.6 | 1.131 | 0.53 | +0.28 | 61.3 | 58.3 | 37.9 | 1.068 | 0.54 |
| measured in [5, 10] ms, twin elsewhere | 49.2 | 46.3 | 24.6 | 23.6 | 0.394 | 0.04 | +0.26 | 39.6 | 35.7 | 25.5 | 0.429 | 0.03 |
| measured in [10, 20] ms, twin elsewhere | 51.7 | 48.9 | 19.5 | 17.6 | 0.462 | 0.03 | -0.04 | 38.4 | 34.4 | 20.3 | 0.507 | 0.01 |
| measured in [5, 20] ms, twin elsewhere | 57.1 | 53.7 | 26.2 | 24.8 | 0.594 | 0.05 | +0.13 | 46.9 | 42.7 | 27.0 | 0.655 | 0.04 |
| measured in [20, 50] ms, twin elsewhere | 53.9 | 51.6 | 23.2 | 22.2 | 0.431 | 0.21 | +0.00 | 39.6 | 36.7 | 25.3 | 0.471 | 0.17 |

The plan's reference "without S8 about 67.4°, edge 0.70" is the per-RIR-median value (67.4°); clip-level it is 69.6°.

## What the table says about the response

1. **Twin early, measured late (twin ≤ T).** Errors fall steadily as T grows (raw 73 → 49°, distance 0.72 →
   0.34 m), but the edge fraction stays at 0.34–0.52 up to T = 30 ms and reaches 0.18 only at T = 50 ms.
2. **One twin window inside the measurement.** [0, 5] ms does as much as twin ≤ 5. [5, 10] and [20, 50] ms
   change almost nothing (edge 0.69, 0.70). [10, 20] and [5, 20] ms lower the raw error to ~60° and raise the
   angle correlation to +0.36…+0.39, but keep the edge fraction at 0.59–0.60 and worsen distance (1.06–1.14 m).
3. **One measured window inside the twin.** Measured [0, 5] ms is the most damaging single window (edge 0.53,
   distance 1.13 m, raw 61.8°). Measured [5, 10] or [10, 20] ms leaves the twin's behaviour almost intact (edge
   0.03–0.04) though raw error rises 7–9° clip-level. Measured [20, 50] ms raises the edge fraction to 0.21.
4. Reading 1–3 together: the earliest 5 ms (direct sound and the near-wall reflection) is sufficient to trigger the
   collapse; once it is measured, twin content later in the response does not undo it (twin in [5, 20] keeps
   edge 0.60). Fixing only the first 5 ms is not enough either (twin ≤ 5: edge 0.52), so the measured 5–50 ms part
   also contributes when the start is twin. An adaptation therefore has to fix at least the first ~50 ms, with
   the first 5 ms mattering most.

## Execution notes

- Phase 0 started 2026-12-01 19:12 UTC (measured and twin rows done). Its queues died at about 20:01 UTC when
  `/dev/shm` (64 MB) filled up while a third process ran next to the two evaluations; 14 conditions remained.
- Phase 0 has no gate, so it was resumed **after phase 2** (pilot training needs a whole GPU): it re-ran from
  2026-12-02 06:10 to 10:13 UTC on both GPUs. The conditions that were cut off mid-run were re-evaluated from
  scratch; no partial outputs were used.

## Exact commands

```
python scripts/twin_adapt/phase0_windows.py build
python scripts/twin_adapt/phase0_windows.py eval --device cuda:0 --conditions <names>
python scripts/twin_adapt/phase0_windows.py table
```
(Python = `/storage/reie/.venv_custom_ssh/bin/python`, from the repo root; driven by
`scripts/twin_adapt/run_phase0_after_pilot.sh`). Per-condition predictions:
`/storage/reie/experiments/twin-adapt/phase0/evals/<condition>/per_entry_preds.csv`; metrics
`phase0/phase0_metrics.json`.

## Not done

Nothing; all 18 rows (16 conditions + 2 references) evaluated.
