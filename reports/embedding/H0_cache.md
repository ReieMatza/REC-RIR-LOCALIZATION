# Embedding headroom test, H0: the feature cache

Locked `best.tar`, eval mode, fp32, `return_embedding=True` → x_CTF [257 × 96], stored in fp16 with the 7 metadata entries and the labels. Protocols and choices: `scripts/embedding/cache.py` (docstring). Cache: `/storage/reie/experiments/embedding/cache/`.

| set | clips | size (GB) | minutes |
|---|---|---|---|
| train_s11 | 100000 | 4.61 | 219 |
| train_s12 | 100000 | 4.61 | 215 |
| val | 5000 | 0.23 | 32 |
| test | 5000 | 0.23 | 22 |
| dech_meas | 13700 | 0.63 | 29 |
| dech_twin | 13700 | 0.63 | 29 |

Times are wall-clock on a shared RTX 6000 Ada (another job on the same GPU for part of the time).

## Check

Cache check: the locked embedding stage and heads on the cached test features give 19.557° / 0.2581 m (reference 19.557° / 0.258 m; pass); on the dEchorate measured cache, 100/100 angle classes and 100/100 distance classes of the first 100 clips equal the direct forward pass (13700/13700 over all clips; angle MAE difference +0.000°; pass).

```json
{
 "test": {
  "angle_mae_deg": 19.5572,
  "distance_mae_m": 0.2581,
  "n": 5000,
  "reference": {
   "angle_mae_deg": 19.557,
   "distance_mae_m": 0.258
  },
  "pass": true
 },
 "dech_meas": {
  "n_compared": 13700,
  "first_100_angle_class_equal": 100,
  "first_100_radius_class_equal": 100,
  "all_angle_class_equal": 13700,
  "all_radius_class_equal": 13700,
  "angle_mae_cache_vs_direct_deg": 0.0,
  "pass": true
 }
}
```
