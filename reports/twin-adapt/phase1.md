# Phase 1 — data for stage 1

**Verdict: data built and checked. Gate G1 FAILS as specified (6 passing BUT rooms, 992 pairs < 1000),
but the BUT echo check is not informative (hit rates equal chance in every room), so the pass/fail split
should not be trusted either way. Arm A of phase 4 is cancelled under the rules unless the author revises G1;
nothing before phase 4 depends on it.** Two further issues for the author are listed at the end
(G2 criterion 3 is unreachable as defined; BUT geometry is inconsistent for about half the pairs).

Code: branch `twin-adapt` of REC-RIR-LOCALIZATION, branched from **f22f17d** (the local `rir_corrupt`
recovery commit, not `origin/main` b2e91de). Phase-1 code at commit `9ae3b15` + later commits listed at the end.

## 1.1 dEchorate arrays 2–5 (`/storage/reie/data/dechorate-arrX`)

| | count |
|---|---|
| pairs written (11 room configs × 4 arrays × 5 mics × 7 sources) | **1540** (220 per source S0, S1, S2, S3, S6, S7, S8) |
| removed by "source behind the wall frame / inward half-space" filter if it were on | **550** (26 % of the 2090 pairs before the filter) — so the filter was switched off with a new flag `--no-back-filter` |
| other script filters (unchanged): non-chirp rows / non-directional-or-omni sources / other arrays | 7590 / 440 / 990 CSV rows |
| twins (`dechorate-arrX-twin/exact`) | 1540, RT60 fit error median 0.0000, 0 above 0.05 |

The CSV has only the "back" filter as a localization filter (the "inward half-space" test is the same
`source_y > mic_y` check). The dEchorate source types are directional S0–S3 and omnidirectional S6–S8.

## 1.2 BUT ReverbDB

**Raw data and rebuilt export.** Raw BUT is at `/storage/data/but/` (9 rooms, already unpacked). The export
script of `Filteted and rotated BUT/` is lost; its convention was reverse-engineered and
`scripts/twin_adapt/build_but_all.py` rebuilds it:
x = BUT Width, y = BUT Depth; the microphone's nearest plan wall is rotated to y = 0 with the same four proper
rotations as `prepare_dechorate_arr01.rotate_to_y0` (old labels kept: y0 "none", yL "180", xL "ccw", x0 "cw");
speaker 1 of each speaker setup; RIR wav copied unchanged (16 kHz as distributed; last `.v##` version, as
`eval_but` reads). **Check: all 66 samples of the old tree are reproduced exactly** (every metadata value and
byte-identical wavs; 0 mismatches). `but-all` contains **all 1674 measurement folders** of the 9 rooms (no
filtering, nothing skipped). Retransmission sessions (`_T` folders: same positions, other date) are kept as
separate samples named `S<setup>-1-T`.

**RT60.** BUT provides an annotated RT60 per pair (`EnvMic<N>RelRT60`). It varies strongly within rooms
(Room112 1.05–4.18 s, Q301 1.08–3.72 s, L207 0.91–3.84 s), and a 4.18 s value crashed gpuRIR. Following the
plan ("RT60 per room: the annotated value"), `rotated.RT60` = **median over the room's pairs of the annotated
per-pair value**; the per-pair value is kept as `rotated.RT60_pair_annotated`. Note: every room except D105 has
pairs above the training corpus RT60 limit of 1.5 s (FiLM clips at 1.5 s); L227's room median is 1.79 s.

**Per room** (twin fit error = gpuRIR Sabine fit error reported by the generator; echo check columns below):

| room | W × D × H (m) | L-shaped | pairs | RT60 (s) | twin fit err (median / max) | 1st-order hit rate | median \|err\| (ms) | chance hit rate | echo pass | pairs kept after 2 ms check |
|---|---|---|---|---|---|---|---|---|---|---|
| Hotel ConferenceRoom2 | 11.05 × 28.20 × 3.33 | no | 124 | 1.473 | 0.0000 / 0.0000 | 0.801 | 0.110 | 0.802 | yes | 28 |
| Hotel Room112 | 2.84 × 4.43 × 2.64 | **yes** | 155 | 1.538 | 0.0000 / 0.0000 | 0.706 | 0.105 | 0.668 | yes | 69 |
| VUT C236 | 4.12 × 6.96 × 3.56 | no | 310 | 1.426 | 0.0000 / 0.0000 | 0.692 | 0.109 | 0.704 | no | 203 |
| VUT D105 | 22.79 × 17.20 × 6.90 | no | 186 | 1.172 | 0.0000 / 0.0017 | 0.707 | 0.107 | 0.707 | yes | 116 |
| VUT E112 | 20.10 × 11.45 × 4.80 | no | 62 | 1.268 | 0.0000 / 0.0000 | 0.648 | 0.105 | 0.632 | no | 13 |
| VUT L207 | 6.90 × 4.58 × 3.14 | no | 279 | 1.227 | 0.0000 / 0.0000 | 0.826 | 0.103 | 0.812 | yes | 170 |
| VUT L212 | 4.63 × 7.50 × 3.10 | no | 155 | 1.147 | 0.0000 / 0.0000 | 0.770 | 0.109 | 0.761 | yes | 108 |
| VUT L227 | 2.60 × 6.16 × 14.28 | no | 310 | 1.786 | 0.0000 / 0.0000 | 0.624 | 0.111 | 0.610 | no | 101 |
| VUT Q301 | 6.94 × 10.78 × 2.60 | no | 93 | 1.410 | 0.0000 / 0.0000 | 0.720 | 0.108 | 0.708 | yes | 49 |

### Echo check (S1 method) and why it does not discriminate on BUT

Method: `scripts/twin_adapt/but_echo_check.py`. BUT RIRs exist only at 16 kHz (the "original rate" here), so
±0.25 ms = ±4 samples. BUT RIRs are delay-compensated, so the direct peak is located in the signal (abs-max in
1–5 ms) and the six first-order reflections are placed at their predicted delays relative to it; a hit is a
prominent peak (S1 rule: ≥ 5 % of |direct| and ≥ 5× pre-onset noise) within ±0.25 ms. Pass rule as specified:
hit rate ≥ 0.7, median |timing error| ≤ 0.15 ms, original ≥ alternatives (x mirrored, y mirrored).

Findings:
1. **The hit rate is at chance in every room.** The chance control (all predicted delays shifted by ±0.75 ms)
   hits as often as the stated geometry (table above, difference ≤ 0.04). A spot check with shifts of +2 ms
   and +3 ms gives 0.61–0.85, same as the stated geometry. The median timing error (~0.105 ms) is what
   random peaks inside ±0.25 ms give at 16 kHz. BUT RIRs are dense at the 5 % prominence level, so the rule
   counts peak density, not geometry.
2. **The mirror alternatives can never beat the original**: mirroring mic and source together leaves every
   image-source distance unchanged, so the hit rates are identical by construction (this was already the case
   in S1: `mirror_along_wall` = `mirror_wall_normal` = `original` there too). A non-trivial alternative
   (room width/depth swapped) scores lower than the original in every room (0.54–0.77).
3. Literal outcome: 6 rooms "pass" (Hotel ConferenceRoom2, Hotel Room112, D105, L207, L212, Q301) with
   **992 pairs → G1 fails** (needs 1000). Given (1), this outcome is noise around the 0.7 threshold.

### BUT geometry vs measured delay

BUT's own metadata gives a distance estimated from each RIR (`RelDistanceRIRMeasured`). After removing the
global offset (−0.57 m), the share of pairs whose stated geometry agrees with it within 0.68 m (= 2 ms):
C236 0.89, L212 0.90, Q301 0.88, L207 0.85, Room112 0.81, D105 0.73, L227 0.45, Hotel ConferenceRoom2 0.25,
E112 0.16. (BUT's README already warns about ConferenceRoom2 and L227.) The 2 ms alignment rule of 1.3
therefore removes about half of BUT (817 / 1674); 857 BUT pairs remain.

### Difference pattern (T0.3(b), no gate)

`scripts/twin_adapt/diff_pattern.py`, using T0's `band_window_energy_frac` unchanged on aligned pair files.
The same code on dEchorate A0/A1 reproduces T0's own table within 0.2 dB. Median dB, measured minus twin,
BUT = the 6 "passing" rooms (540 aligned pairs), dEchorate = A0/A1 (685 aligned pairs):

| band | BUT ±1 ms | BUT 1–5 | BUT 5–20 | BUT 20–50 | BUT 50+ | dE ±1 ms | dE 1–5 | dE 5–20 | dE 20–50 | dE 50+ |
|---|---|---|---|---|---|---|---|---|---|---|
| 125 Hz | +5.3 | +7.9 | +9.3 | +10.0 | +5.7 | −5.3 | −3.4 | −2.6 | +1.7 | +1.5 |
| 250 Hz | +5.6 | +6.2 | +7.1 | +6.3 | +2.6 | +1.2 | +7.6 | +3.5 | +6.7 | +5.5 |
| 500 Hz | +3.4 | +4.9 | +5.1 | +2.6 | −0.8 | +5.5 | +4.9 | +1.9 | +1.7 | +2.2 |
| 1 kHz | +1.5 | +1.8 | +2.1 | +1.7 | −2.4 | +5.7 | +2.4 | +2.9 | −1.1 | −1.2 |
| 2 kHz | −0.9 | −1.2 | −0.4 | −0.6 | −4.2 | +4.2 | +3.0 | +1.4 | +0.3 | −3.1 |
| 4 kHz | +1.0 | −0.4 | +0.8 | +0.1 | −4.1 | −1.6 | −2.5 | −3.9 | −5.0 | −7.0 |
| 4–8 kHz | +0.6 | −1.3 | +0.7 | −0.0 | −5.9 | −7.7 | −7.8 | −8.6 | −8.8 | −11.1 |

Cell-wise correlation BUT vs dEchorate r = 0.44, mean |difference| 4.2 dB. **In two sentences:** the patterns
share a mid-band (250–500 Hz) excess of the measurement over the twin and a late-tail (50 ms+) deficit above
2 kHz. They differ at the edges: BUT has a strong 125 Hz excess at all times where dEchorate has an early
deficit, and BUT has no broadband high-frequency deficit where dEchorate is 8–11 dB below its twin above 4 kHz.

## 1.3 Pair files (`/storage/reie/data/twin-adapt-pairs/<tree>/{twin,meas}/*.npz`, `index.csv`, `summary.json`)

`scripts/twin_adapt/build_pair_files.py`. Keys `rir` (measured, peak-normalised, (1,1,T)), `rir_target`
(aligned + direct-peak-scaled twin, cropped/zero-padded to the measured length; = `rir` in `meas/`), `rir_dp`
(±2 ms around the direct peak of `rir_target`), `fs`, `RT60`, `room_sz`, `pos_rcv`, `pos_src` (rotated frame,
float64). Flat directory with unique basenames (MyDataset sorts RIR paths by basename).

**Direct peak.** dEchorate: abs-max (the definition of `gen_real_datapair` and S4). BUT: abs-max inside 1–5 ms,
because the abs-max of a BUT RIR is the direct sound in only 21–74 % of RIRs per room (occluded microphones),
while BUT's delay compensation puts the direct sound at ~2 ms.

**2 ms rule.** residual = (measured peak − twin peak)/fs (+ BUT's measured distance / 340 for BUT, since BUT RIRs
are shifted by BUT's own measured delay), minus its median **per loudspeaker type**: dEchorate directional and
omnidirectional sources have different latencies (median shift −1 sample for S0–S3, +18…+24 samples ≈ 1.4 ms
for S6–S8). Pairs with |residual| > 2 ms are excluded (mostly pairs whose strongest peak is not the direct sound).

| tree | pairs | excluded | excluded by source | shift q05 / q50 / q95 (samples) | \|residual\| q50 / q90 kept (ms) |
|---|---|---|---|---|---|
| dechorate-arrX (A2–A5) | 1540 | 85 | S0 3, S1 14, S6 22, S7 6, S8 40 | −2 / 0 / 28 | 0.06 / 0.13 |
| dechorate-arr01 (A0/A1, eval only) | 748 | 63 | S1 5, S2 8, S3 11, S6 11, S7 18, S8 10 | −5 / 0 / 61 | 0.06 / 0.31 |
| but-all | 1674 | 817 | see room table | −673 / −154 / −9 | 0.52 / 1.57 |

Histogram: `phase1/alignment_shift_hist.png`.

**Room-parameter equality (100 pairs per tree):** `MyDataset._extract_room_params(pair.npz)` equals
`eval_but.compute_room_params_from_row(entry)` exactly (max |diff| 0.0) on dechorate-arrX, dechorate-arr01 and
but-all.
(A first build stored positions as float32 and differed by 6e-8; positions are now float64.)

## 1.4 Dataset change

`dataset/dataset_RecRIR.py`: an `.npz` with `rir_target` gives input `noisy = source * rir + noise` (noise level
relative to the direct-path target, as before), `reverb` target `source * rir_target`, `target` `source * rir_dp`,
same crop, angle/radius class −1 (localization map skipped). Other files unchanged.

`scripts/twin_adapt/test_pair_dataset.py`, all passed:
- identity: a synthetic `.npz` copied with `rir_target = rir` returns identical tensors to the original
  (noisy, reverb, target, labels, room params) for 12 (index, seed) cases;
- pair path: twin vs meas pair file of the same pair → same input (corr 0.9999), different reverb target
  (corr 0.22), labels −1.

## Gate G1

**FAIL as specified** (6 passing rooms, 992 pairs). Per the plan: arm A of phase 4 is cancelled and arm B uses
`dechorate-arrX` only — unless the author replaces the echo criterion. Phase 4 can only start after G2, so
there is time to decide. Suggestion: replace "hit rate ≥ 0.7" by "hit rate exceeds the chance control by
≥ 0.15" (no room would pass on present numbers) or by the 2 ms geometry-consistency share (e.g. ≥ 0.8:
C236, L207, L212, Q301, Room112 → 545 kept pairs).

## Issues for the author

1. **G1 / echo check** — see above.
2. **G2 criterion 3 is unreachable as defined.** On the held-out sources S3 + S7 the "best per-microphone
   constant" (per room configuration and microphone, median of the true angles of the same RIRs) is the
   midpoint of only two angles per microphone and scores **11.5°** raw. The simulated twin itself (the ideal
   that adaptation can approach) scores **20.4°** raw on S3 + S7 (edge fraction 0.00). So even a perfect
   adaptation fails criterion 3. The same holds for the phase-5 success criterion of arm B. A non-oracle
   constant (per microphone, median of the true angles of the *training* sources S0, S1, S2, S6, S8) would be
   the natural replacement. The pilot runs either way; the author decides before the G2 decision.
3. "Without S8 about 67.4°" in the plan's reference values is the per-RIR-median MAE (S4's table); the
   clip-level value is 69.6°. Reports give both, labelled.

## Exact commands

```
python scripts/prepare_dechorate_arr01.py --arrays 2,3,4,5 --no-back-filter --out-dir /storage/reie/data/dechorate-arrX
python scripts/gen_dechorate_twin_rirs.py --input-root /storage/reie/data/dechorate-arrX --out-root /storage/reie/data/dechorate-arrX-twin exact
python scripts/twin_adapt/build_but_all.py build && python scripts/twin_adapt/build_but_all.py check
python scripts/gen_dechorate_twin_rirs.py --input-root /storage/reie/data/but-all --out-root /storage/reie/data/but-all-twin exact
python scripts/twin_adapt/but_echo_check.py
python scripts/twin_adapt/build_pair_files.py --dataset dechorate --meas-root /storage/reie/data/dechorate-arrX --twin-root /storage/reie/data/dechorate-arrX-twin/exact --out-root /storage/reie/data/twin-adapt-pairs/dechorate-arrX
python scripts/twin_adapt/build_pair_files.py --dataset dechorate --meas-root /storage/reie/data/dechorate-arr01 --twin-root /storage/reie/data/dechorate-arr01-twin/exact --out-root /storage/reie/data/twin-adapt-pairs/dechorate-arr01
python scripts/twin_adapt/build_pair_files.py --dataset but --meas-root /storage/reie/data/but-all --twin-root /storage/reie/data/but-all-twin/exact --out-root /storage/reie/data/twin-adapt-pairs/but-all
python scripts/twin_adapt/diff_pattern.py --but-rooms Hotel_SkalskyDvur_ConferenceRoom2 Hotel_SkalskyDvur_Room112 VUT_FIT_D105 VUT_FIT_L207 VUT_FIT_L212 VUT_FIT_Q301
python scripts/twin_adapt/test_pair_dataset.py
```
(all with `/storage/reie/.venv_custom_ssh/bin/python`, from the repo root)

## Not done

- Nothing in phase 1 is left undone. Phase 0 (evaluation only) is still running on both GPUs; its report
  follows when the 18 conditions are evaluated.

## Author decisions (2026-12-01) and their implementation

1. **Held-out-source reference.** For G2 criterion 3, arm B's phase-5 criterion and every held-out-source
   comparison (phase 3 included), the reference is a constant per room configuration and microphone, fitted on
   the **training sources S0, S1, S2, S6, S8** (median of their true angles; same for distance), applied to
   S3 + S7 (`eval_ckpt.trainsrc_constant`). On A0/A1 S3 + S7 it scores **43.16° raw / 33.69° folded /
   0.90 m** (220 RIRs). Reported next to it: the old per-microphone constant of the same RIRs, **11.53°
   (oracle, not a gate)**, and the twin, **20.37° clip-level / 18.33° RIR-median (ceiling)**. The locked model
   on measured S3 + S7: 68.04° clip / 65.97° RIR-median, edge fraction 0.61.
   For phase 3, each fold's reference uses the six sources that are not held out in that fold.
   *How the 35.4° of the existing "microphones and sources held out" run (`a6-dechorate-micsrc-s2033`) was
   computed:* `eval_but.grouped_metrics`, called by `train_but_loso._pool` on the pooled test clips of the 3
   folds (220 test RIRs = 3 folds × 22 held-out-mic positions × 4 held-out sources, 20 clips each). For each
   microphone position (room configuration / microphone) it takes the constant on a 1° grid that minimises the
   clip MAE over that position's **own test clips** (i.e. the median of the held-out sources' true angles), then
   averages the errors weighted by clips. It is therefore an oracle fitted on the test RIRs, of the same kind as
   the 11.5° above.
2. **G1 replaced.** A BUT room is used if its geometry-consistency share is ≥ 0.8 and it is a shoebox.
   Share = fraction of pairs with |(BUT measured distance − stated-geometry distance) − global median (−0.565 m)|
   ≤ 0.686 m (2 ms at 343 m/s). Used: **C236 (0.894), L207 (0.853), L212 (0.897), Q301 (0.882)**; Room112
   (0.806) excluded as L-shaped; all others < 0.8 (`phase1/but_geometry_consistency.csv`). Within these rooms
   only pairs passing the 2 ms rule: arm A trains on **C236 203 + L207 170 + Q301 49 = 422 pairs** and holds out
   **L212 (108 pairs)** for its selection metric. Arm A is exploratory: its twins are verified only for the
   direct path. Arm B uses `dechorate-arrX` only (1021 pairs of S0, S1, S2, S6, S8).
3. Tables give both per-RIR-median and clip-level values, labelled.
