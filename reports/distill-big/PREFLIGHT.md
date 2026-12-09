# D-big pre-flight (2026-12-09)

Source files are `preflight/preflight.json` and `preflight/counts.json`; the code is `scripts/distill/big_preflight.py`
and `big_data.py`.

## Teacher ceilings (locked model on the twin `rir_target`, 20 clips per RIR, SNR 20)

| Test set | RIRs | raw ° | raw ° (per-RIR median) | folded ° | dist m | edge | pairwise order acc. (pairs) | within-mic r (median) | within-mic r (clip) |
|---|---|---|---|---|---|---|---|---|---|
| T1 = A1 × S3/S7 | 94 | 18.7 | 16.7 | 14.8 | 0.37 | 0.01 | 0.925 (40) | 0.54 | 0.43 |
| T2 = A0 × S0/S1/S2/S6 | 203 | 44.4 | 42.1 | 22.6 | 0.33 | 0.01 | 0.573 (281) | 0.28 | 0.24 |
| **T3 = A0 × S3/S7 (main)** | 97 | 22.7 | 20.2 | 21.4 | 0.30 | 0.00 | **0.976** (42) | **0.86** | 0.72 |

The thresholds are min(0.75, 0.8 × ceiling) for order accuracy and min(0.5, 0.75 × ceiling) for within-mic r:

| Test set | Order accuracy | Within-mic r |
|---|---|---|
| T3 | 0.75 | 0.50 (unchanged from the plan) |
| T1 | 0.74 | 0.40 |
| T2 | 0.46 | 0.21 |

**T2 is a weak test.** Even on the twin, the teacher is poor on A0 × training sources (42° raw, order accuracy 0.57).
Its thresholds are therefore low, and T2 should be read as secondary.

## Training pairs

| | G1 (arr01 A1, S0/S1/S2/S6) | G2 (arrays 2–5) | G3 (BUT C236/L207/L212/Q301) |
|---|---|---|---|
| Candidates | 213 | 841 | 530 |
| Dropped, source behind the microphone | 0 | 319 | 157 |
| Dropped, teacher error > 20° on the twin | 61 (S0 4, S1 1, **S2 50**, S6 6) | — | — |
| **Final** | **152** | **522** | **373** |

- **Total:** 1,047 pairs.
- **S2 is nearly absent from G1.** The teacher's median twin error on S2 at A1 is 36.4°, against 2.9–8.0° for
  S0, S1 and S6, so 50 of the 53 S2 pairs fail the filter. G1 is therefore S0 51, S1 54, S2 3, S6 44. The KL term
  (G1 only) carries almost no S2.
- **Aligned test pairs:** T1 94, T2 203, T3 97.

## σ for the embedding and trunk terms (2,000 clips, balanced by group, seed 7)

σ_d (z): median 0.358, range 0.117–1.481. σ_c (H): median 0.157, range 0.118–0.403. Saved in
`experiments/distill-big/sigma.pt`.

## Balanced sampling check (1,000 draws, seed 2024)

The draws came out G1 359 / G2 300 / G3 341 (expected 333 each; ± 15 is one standard deviation).

## Note

The first pre-flight run crashed in the filter step. `g1.gt` resolved to the pandas `DataFrame.gt` method instead
of the `gt` column. I fixed this in `big_data.py` and re-ran the filter, σ and sampling steps; the teacher step
was not re-run.
