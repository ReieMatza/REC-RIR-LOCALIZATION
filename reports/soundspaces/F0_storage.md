# F0: folders over 5 GB (for the author; nothing was deleted)

Host reie-ssh4-0-42, 2027-01-01. `/storage`: **305 GB free** of 8.0 TB (97 % used, shared volume). The renderings need 0.56 GB, so item 33 does not need any space freed.

Sizes are `du` on disk (GiB). "Modified" is the date of the folder itself, which changes when an entry directly inside is added or removed. "Used by" is an exact-name search in `reports/`, `scripts/`, `dataset/` and `config/`; a folder read only
through another path would be missed.

## `/storage/reie/data/rec-rir/` (stored in `/storage/data/reie/rec-rir/`)

| Folder | Size | Modified | Used by | Status |
|---|---|---|---|---|
| `speech` | 31.2 | 2026-10-18 | speech lists of the locked model and of every evaluation | **protected** |
| `rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033` | 8.7 | 2026-11-15 | **the locked corpus** | **protected** |
| `rir-uniform-angle-fullroom-edge-y0-band-min03-ow02` | 8.7 | 2026-06-19 | no report; 4 older configs | candidate |
| `rir-w-localization` | 8.7 | 2026-01-17 | no report; 3 older configs, a comment in `gen_rir.py` | candidate |
| `rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-zfree-s2028` | 8.7 | 2026-09-30 | nothing found | candidate |
| `rir-fixed-room-list` | 8.7 | 2026-01-21 | no report; 6 older configs | candidate |
| `rirs` (`as_in_paper`) | 8.7 | 2026-01-07 | no report; `gen_fpath_txt.py` | candidate |

Below 5 GB, listed because they are old corpora of the same kind (4.3 GB each): `…-center-zfree-s2029` (nothing found), `…-w09-z152-185-s2031` (nothing found), `…-w09-zfree-s2030` (10 older configs, `prepare_dechorate_mix.py`),
`…-w16-zfree-s2032` (7 older configs).

## `/storage/reie/experiments/`

| Folder | Size | Modified | Used by | Status |
|---|---|---|---|---|
| `embedding` | 15.4 | 2026-12-22 | `reports/embedding/` (items 18, 21, 21b) | **protected** (a plan since stage 3). 11.0 of it is `cache/`, computed features that the code can rebuild: the author could free it if the embedding track is closed |
| `id-distill` | 8.8 | 2026-12-25 | E1, D, D-clean, D-diff, L-full, L-more, K | **protected** |

No other folder in `experiments/` is over 5 GB (next: `data-limit`, 2.5). Protected whatever its size: `free-mic-z-h100-miczfree-s2033` (the locked checkpoint, 1.0) and every `dechorate-*` folder.

## What could be freed

The five candidates over 5 GB hold about **43 GB**; the four corpora below 5 GB about 17 GB more. Before deleting one, check that its older checkpoints no longer need to be reproduced: the configs still name these folders. This project holds only a small part
of the 7.7 TB in use, so freeing these does not change the fill level of the volume much.
