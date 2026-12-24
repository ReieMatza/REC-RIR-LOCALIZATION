# K group G2: HT twins for dEchorate arrays A2–A5 (QUEUE 24b)

**Check PASS** (100 random pairs, `random_state=0`): max |diff| of the 7 room parameters, pair file (`MyDataset._extract_room_params`) against the twin's metadata: 0; room size, RT60 and positions in the pair file against the clamped original metadata: 0; height and RT60 used for the simulation against the clamped metadata: 0.

- **Pairs: 1455**, the same A2–A5 pairs that passed the 2 ms rule with the stored twins; the rule was not applied again.
- **Clamps:** height 2.355 → 2.5 m (all pairs); RT60 below 0.2 s → 0.2 s for 822 pairs. Microphone-to-wall distance unchanged.
- **Same draws as the stored twins:** the unchanged twin, re-simulated with the replayed absorption weights, differs from the stored wav by at most 3.1e-05 (peak-normalised; 0 of 1455 above 1e-3).
- **RT60 fit error (Sabine):** HT max 0.00081 s; stored max 0.024 s.
- **Alignment as in stage 3:** direct peak of the HT twin at the stored pair's twin sample. In 18 pairs the HT twin's largest sample is more than 2 samples away from it, a reflection (S1 8, S3 2, S6 6, S8 2); direct / largest sample: median 1.000, 5 % quantile 1.000, min 0.598.
- **Stored twin peak against the geometric direct sound** (distance / 343 m/s): more than 2 samples away in 7 pairs (S1 4, S6 3). A0/A1 pairs of this kind (T6) were dropped in stage 3; here the pairs are kept, because the queue fixes the same 1 455 pairs.

## Pairs per array and loudspeaker

| array | S0 | S1 | S2 | S3 | S6 | S7 | S8 |
|---|---|---|---|---|---|---|---|
| A2 | 55 | 55 | 55 | 55 | 52 | 52 | 50 |
| A3 | 55 | 50 | 55 | 55 | 50 | 55 | 55 |
| A4 | 52 | 48 | 55 | 55 | 45 | 53 | 21 |
| A5 | 55 | 53 | 55 | 55 | 51 | 54 | 54 |

## Files

- Twins: `/storage/reie/data/dechorate-arrX-twin/HT`; pairs and `index.csv`: `/storage/reie/data/positions-pairs/arrX-HT`.
- Code: `scripts/positions/g2_ht.py twins pairs check`; K-more reads this index (`scripts/positions/k.py`).
- `positions-pairs/arrX-clamped` (stored twins, clamped metadata) is superseded; no run used it.
