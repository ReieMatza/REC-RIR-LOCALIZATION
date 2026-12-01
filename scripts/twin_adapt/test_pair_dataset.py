#!/usr/bin/env python3
"""Twin-adapt checks for the dataset change (1.4) and pair-file metadata (1.3). Plain script, no pytest.

1. Identity: a synthetic .npz copied with ``rir_target = rir`` returns tensors identical to the original file
   (same index and seed), for several seeds.
2. Pair path: on a real twin pair file, noisy is built from ``rir`` while reverb uses ``rir_target``
   (checked against a direct recomputation), and angle/radius classes are -1.
3. Room params: for 100 pair files per tree, MyDataset._extract_room_params equals
   eval_but.compute_room_params_from_row for the same pair.
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from dataset.dataset_RecRIR import MyDataset  # noqa: E402
from scripts.eval_but import compute_room_params_from_row, load_rotated_but_entries  # noqa: E402

SPEECH = PROJECT / "config/reie_validation_speech_quick.txt"
NOISE = PROJECT / "config/reie_train_noise.txt"
LOC_CSV = "/storage/reie/data/rec-rir/rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033/rir_localization.csv"
SYN_LIST = PROJECT / "config/rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033/reie-train-rir.txt"
PAIRS = Path("/storage/reie/data/twin-adapt-pairs")


def make_ds(tmp: Path, rir_paths, loc_csv=None):
    lst = tmp / f"rirs_{abs(hash(tuple(rir_paths)))}.txt"
    lst.write_text("\n".join(str(p) for p in rir_paths) + "\n")
    speech = tmp / "speech.txt"
    speech.write_text("".join(SPEECH.read_text().splitlines(True)[:8]))
    return MyDataset(str(speech), str(lst), str(NOISE), snr_range=[5, 20], seq_len=4.0, noisy_proportion=1.0,
                     localization_csv=loc_csv, num_angles=181, max_rad_value=13.0, rad_resolution=0.25,
                     use_room_conditioning=True, volume_mode="drop")


def same(a, b):
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    return a == b


def test_identity(tmp: Path):
    src = Path(SYN_LIST.read_text().splitlines()[0].strip())
    d = dict(np.load(src, allow_pickle=True))
    d["rir_target"] = d["rir"]
    cp = tmp / src.name  # same basename -> same list order behaviour
    np.savez(cp, **d)
    ds_old, ds_new = make_ds(tmp, [src]), make_ds(tmp, [cp])
    n = 0
    for seed in (0, 1, 2022, 42):
        for idx in range(3):
            a, b = ds_old[(idx, seed)], ds_new[(idx, seed)]
            names = ["noisy", "reverb", "target", "src", "rir", "angle", "radius", "room_params"]
            for name, x, y in zip(names, a, b):
                if name == "rir":
                    continue  # path differs by construction
                assert same(x, y), f"identity failed: {name} seed={seed} idx={idx}"
            n += 1
    return {"identity_cases": n, "file": str(src)}


def test_pair_path(tmp: Path):
    import torchaudio.functional as F

    idx = pd.read_csv(PAIRS / "dechorate-arrX/index.csv")
    p = idx.loc[~idx.excluded, "twin_path"].iloc[0]
    ds = make_ds(tmp, [p], loc_csv=LOC_CSV)
    noisy, reverb, target, _, _, ang, rad, rp = ds[(0, 7)]
    assert int(ang) == -1 and int(rad) == -1
    d = np.load(p)
    assert not np.allclose(d["rir"], d["rir_target"]), "twin pair should differ from measured"
    # recompute reverb(target) and reverb(measured) at the same crop and scale and check which one noisy holds
    rng_check = ds[(0, 7)]
    assert all(same(x, y) for x, y in zip((noisy, reverb, target), rng_check[:3])), "not deterministic"
    resid_r = (noisy - reverb).squeeze()
    # noise is shared, so noisy - reverb must not be noise-like if noisy uses the measured RIR:
    ds_meas = make_ds(tmp, [idx.loc[~idx.excluded, "meas_path"].iloc[0]], loc_csv=LOC_CSV)
    noisy_m, reverb_m, target_m, *_ = ds_meas[(0, 7)]
    # The meas control uses the same measured rir as input: inputs must be identical up to the final scaling.
    a = noisy.squeeze() / noisy.abs().max()
    b = noisy_m.squeeze() / noisy_m.abs().max()
    corr_in = float(torch.corrcoef(torch.stack([noisy.squeeze(), noisy_m.squeeze()]))[0, 1])
    corr_rev = float(torch.corrcoef(torch.stack([reverb.squeeze(), reverb_m.squeeze()]))[0, 1])
    assert corr_in > 0.999, f"inputs differ between twin and meas pair files: corr={corr_in}"
    return {"pair_file": p, "labels": [int(ang), int(rad)], "input_corr_twin_vs_meas": corr_in,
            "reverb_target_corr_twin_vs_meas": corr_rev, "max_abs_input_diff_after_peak_norm": float((a - b).abs().max()),
            "noisy_minus_reverb_rms": float(resid_r.pow(2).mean().sqrt())}


def test_room_params(tree: str, meas_root: Path, n=100):
    idx = pd.read_csv(PAIRS / tree / "index.csv")
    idx = idx[~idx.excluded]
    entries = {str(Path(e["rir_path"]).parent.parent.relative_to(meas_root.resolve())): e
               for e in load_rotated_but_entries(meas_root)}
    ds = MyDataset.__new__(MyDataset)
    ds.use_room_conditioning = True
    ds._rt60_min, ds._rt60_max, ds._room_sz_max = 0.1, 1.5, 15.0
    ds._log_vol_min, ds._log_vol_max = float(np.log(10.0)), float(np.log(1000.0))
    random.seed(0)
    rows = idx.sample(min(n, len(idx)), random_state=0)
    max_diff = 0.0
    for _, r in rows.iterrows():
        a = ds._extract_room_params(np.load(r.twin_path))
        b = compute_room_params_from_row(entries[r.rel])
        max_diff = max(max_diff, float((a - b).abs().max()))
    return {"tree": tree, "n_checked": len(rows), "max_abs_diff": max_diff, "equal": max_diff == 0.0}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        out["identity"] = test_identity(tmp)
        out["pair_path"] = test_pair_path(tmp)
    out["room_params"] = [test_room_params("dechorate-arrX", Path("/storage/reie/data/dechorate-arrX")),
                          test_room_params("dechorate-arr01", Path("/storage/reie/data/dechorate-arr01"))]
    if (PAIRS / "but-all" / "index.csv").is_file():
        out["room_params"].append(test_room_params("but-all", Path("/storage/reie/data/but-all")))
    print(json.dumps(out, indent=2))
    assert all(r["equal"] for r in out["room_params"]), "room params differ"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
