# P0: extra measured data with known geometry

**Interim (2026-12-22 16:10Z): ACE's 32-channel Eigenmike set (14.2 GB) is still downloading; it adds at most 14 geometries (7 rooms x 2 positions). Everything else is final.**

**Total: 204 new kept geometries and 472 kept pairs** (2 ms rule), against dEchorate A0/A1's 14 array × loudspeaker cells. Of them 10 pairs are in distribution (stage-1 rules, label only).

**Gate D0: PASS** (usable for D-big if ≥ 100 new kept geometries pass the 2 ms rule).

Plan: `reports/positions/EXPERIMENTS_POSITIONS.md`, stage P0. Code: `scripts/positions/` (`p0_common.py`, `p0_<dataset>.py`, `p0_report.py`); trees `/storage/reie/data/external-trees/<dataset>` (rotated frame, B1 clamps), twins `<dataset>-twin/exact` (gen_dechorate_twin_rirs.py), pairs `/storage/reie/data/twin-adapt-pairs/<dataset>` (build_pair_files.py, direct peak = abs-max, 2 ms rule with the median per recording chain: MIRaGe one chain; ACE per session = room x microphone position, because ACE's sessions have different latencies, position 1 about +3 to +5 ms against position 2). Per-pair table: `P0/pairs.csv`.

| dataset | licence | RIRs | pairs written | kept (2 ms) | ID | distinct geometries | kept geometries | ID geometries | rooms | room-parameter equality |
|---|---|---|---|---|---|---|---|---|---|---|
| mirage | free of charge for research (MIRaGe page; no explicit licence file) | 468 | 468 | 422 | 0 | 156 | 154 | 0 | 3 | 100 checked, max diff 0.0e+00 |
| ace | CC BY 4.0 (Zenodo record; Imperial's page states CC BY-ND 4.0) | 56 | 56 | 50 | 10 | 56 | 50 | 10 | 7 | 50 checked, max diff 0.0e+00 |

Geometry = room × microphone position × source position, ignoring reverberation settings (MIRaGe's three T60 settings share one geometry). ID = all of R1–R13 (R11/R12 on the unclamped height and RT60 with stage 1's extended ranges; R1 fails for rooms flagged as not a clean shoebox).

## Failing rules (pairs; a pair can fail several)

| dataset | R1 | R12 | R13 | R3 | R5 | R6 |
|---|---|---|---|---|---|---|
| ace | 16 | 0 | 6 | 39 | 14 | 6 |
| mirage | 0 | 156 | 46 | 468 | 0 | 147 |

## Per dataset

### mirage

- Source: https://asap.ite.tul.cz/downloads/mirage/ (Google Drive), MIRaGe_Utils (MIT). Used: 25 OOG positions + grid centre vertex, 6 arrays (central microphone), T60 100/300/600 ms; ATFs estimated from the white-noise recordings.
- Licence: free of charge for research (MIRaGe page; no explicit licence file).
- Geometry source and choices: see the docstring of `scripts/positions/p0_mirage.py`. Peak vs time of flight (samples): {'median': -6.295626814868896, 'q05': -21.406162257363814, 'q95': -2.6217733450415466}.
- Histograms: `P0/hist_mirage.png`.

### ace

- Source: Zenodo 6257551. Used: 7 rooms x 2 microphone positions x 5 arrays (channel 1).
- Licence: CC BY 4.0 (Zenodo record; Imperial's page states CC BY-ND 4.0).
- Geometry source and choices: see the docstring of `scripts/positions/p0_ace.py`.
- Histograms: `P0/hist_ace.png`.

## Skipped

- ACE `Single` set: it is channel 1 of the cruciform in every room and position (peak normalised cross-correlation 0.998-1.000, shifted by up to 7 ms), so it adds no geometry; not used.

- MeshRIR S32-M441 (Koyama et al., arXiv:2106.10801; Zenodo 5500451, CC BY 4.0): 441 x 32 IRs downloaded (3.5 GB). Skipped: the positions are given relative to the centre of the 1 x 1 m measurement square (data.json, pos_mic.npy, pos_src.npy) and the room only as 'approximate dimensions 7.0 x 6.4 x 2.7 m'; where the square, the loudspeakers and the floor lie in the room is not given, so the microphone-to-wall distance, the rotation to our frame and the twin cannot be computed.
- C4DM classroom (Stewart and Sandler 2010; c4dm.github.io/isophonics.net): 130 omnidirectional RIRs downloaded (51.7 MB). Skipped: positions are given only relative to the loudspeaker (50 cm grid, 10 rows x 13 columns, 8th column on axis) and the room only as 'roughly 7.5 x 9 x 3.5 m'; no loudspeaker or microphone coordinates relative to the walls, so the microphone-to-wall distance, the rotation to our frame and the twin cannot be computed.
