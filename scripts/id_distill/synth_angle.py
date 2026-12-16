#!/usr/bin/env python3
"""ID-distill stage 1b.1: the locked model's synthetic test error by true angle, source-line offset and elevation.

Clips: full_test_cache_c2.pt (locked corpus test split, n = 5000, SNR U[5, 20] dB, held-out C2 speech and noise, seed 2024;
the clips of the 19.557 deg reference). Geometry: rir_cfg.npz, clip i = test RIR 105000 + i (checked against the cached
angle class, radius class and room parameters). Errors are on the class labels (1 deg; 0.25 m), as in the reference.
flip = raw error > 90 deg and folded error < 30 deg (plan 1b.1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from envelope import CORPUS, quantities  # noqa: E402
from scripts.twin_adapt.eval_ckpt import LOCKED, SYN_CACHE, load_model  # noqa: E402

OUT = Path("/storage/reie/experiments/id-distill/stage1b")


def errors(d, p="pred_angle", g="gt_angle"):
    raw = (d[p] - d[g]).abs()
    fold = np.minimum(raw, (d[p] - (180 - d[g])).abs())
    return raw, fold, ((raw > 90) & (fold < 30)).astype(float)


def main(dev="cuda:0"):
    OUT.mkdir(parents=True, exist_ok=True)
    c = torch.load(str(SYN_CACHE), map_location="cpu")
    model, cfg, ep, steps = load_model(LOCKED, dev)
    x, r = c["input_ft"], c["room_params"].float()[:, :7]
    pa, pr = [], []
    with torch.no_grad():
        for i in range(0, len(x), 32):
            o = model(x[i:i + 32].float().to(dev), room_params=r[i:i + 32].to(dev))
            pa.append(o[3].argmax(1).cpu()); pr.append(o[4].argmax(1).cpu())
    d = pd.DataFrame({"pred_angle": torch.cat(pa).numpy(), "gt_angle": c["angle_class"].numpy(),
                      "pred_dist": torch.cat(pr).numpy() * .25, "gt_dist": c["radius_class"].numpy() * .25})
    pars = np.load(CORPUS / "rir_cfg.npz", allow_pickle=True)["rir_pars"][105000:110000]
    assert [p["index"] for p in pars] == list(range(105000, 110000))
    L, m, s = (np.array(v, dtype=float) for v in ([p["room_sz"] for p in pars], [p["pos_rcv"][0] for p in pars], [p["pos_src"][0] for p in pars]))
    q = quantities(L, m, s, [p["RT60"] for p in pars])
    assert (np.abs(np.floor(q["angle"]) - d.gt_angle) <= 1).all() and (np.abs(np.round(np.minimum(q["dist_h"], 13) / .25) * .25 - d.gt_dist) < .26).all()
    assert np.abs(r[:, 1:4].numpy() - L / 15).max() < 1e-4 and np.abs(r[:, 4:7].numpy() - m / L).max() < 1e-4
    for k in ("angle", "dist_h", "elev_abs", "src_front", "mic_wall_y0", "mic_side_wall", "room_z", "rt60"):
        d[k] = q[k]
    d["side_wall_mic"] = (q["mic_wall_y0"] >= q["mic_wall_other_min"]).astype(int)
    d["raw"], d["fold"], d["flip"] = errors(d)
    d["dist_err"] = (d.pred_dist - d.gt_dist).abs()
    d.to_csv(OUT / "synth_per_clip.csv", index_label="clip", float_format="%.5g")
    print(json.dumps(dict(n=len(d), raw=d.raw.mean(), dist=d.dist_err.mean(), flip=d.flip.mean(), epoch=ep, steps=steps), default=str))


if __name__ == "__main__":
    main()
