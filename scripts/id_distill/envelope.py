#!/usr/bin/env python3
"""ID-distill stage 1.1: empirical envelope of the locked corpus (training split).

Source: rir_cfg.npz of the corpus (one dict per RIR: RT60, room_sz, pos_src, pos_rcv; index < 100000 = train).
`--check N` compares N random training .npz files with the configuration list. rir_localization.csv is
compared with the recomputed angle and radius for every training RIR.
Writes <EXP>/envelope.json and <EXP>/corpus_train_geometry.npz (per-RIR quantities, for the histograms).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CORPUS = Path("/storage/reie/data/rec-rir/rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033")
EXP = Path("/storage/reie/experiments/id-distill")


def quantities(L, m, s, rt60):
    """All rule quantities, in the rotated frame. L, m, s: (N, 3)."""
    L, m, s = (np.asarray(a, dtype=np.float64) for a in (L, m, s))
    d = s - m
    h = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0
    return {
        "room_x": L[:, 0], "room_y": L[:, 1], "room_z": L[:, 2], "rt60": np.asarray(rt60, dtype=np.float64),
        "mic_wall_y0": m[:, 1],
        "mic_side_wall": np.minimum(m[:, 0], L[:, 0] - m[:, 0]),
        "mic_wall_other_min": np.minimum(np.minimum(m[:, 0], L[:, 0] - m[:, 0]), L[:, 1] - m[:, 1]),
        "mic_z": m[:, 2],
        "src_front": d[:, 1],
        "src_wall_min": np.minimum.reduce([s[:, 0], L[:, 0] - s[:, 0], s[:, 1], L[:, 1] - s[:, 1]]),
        "src_z": s[:, 2],
        "elev_abs": np.abs(np.degrees(np.arctan2(d[:, 2], np.maximum(h, 1e-9)))),
        "elev": np.degrees(np.arctan2(d[:, 2], np.maximum(h, 1e-9))),
        "dist_h": h, "dist_3d": np.linalg.norm(d, axis=1),
        "angle": np.where(ang > 180, 360 - ang, ang),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=200)
    a = ap.parse_args()
    c = np.load(CORPUS / "rir_cfg.npz", allow_pickle=True)
    args = c["args"].item()
    n_tr = int(args["rir_nums"][0])
    pars = [p for p in c["rir_pars"] if p["index"] < n_tr]
    assert len(pars) == n_tr and all(len(p["pos_src"]) == 1 and len(p["pos_rcv"]) == 1 for p in pars)
    L = np.array([p["room_sz"] for p in pars])
    m = np.array([p["pos_rcv"][0] for p in pars])
    s = np.array([p["pos_src"][0] for p in pars])
    rt = np.array([p["RT60"] for p in pars])
    q = quantities(L, m, s, rt)
    loc = pd.read_csv(CORPUS / "rir_localization.csv")
    idx = loc.rir_path.str.extract(r"/train/(\d+)\.npz")[0]
    loc = loc[idx.notna()].assign(i=idx.dropna().astype(int)).set_index("i").loc[[p["index"] for p in pars]]
    chk = {"csv_max_abs_angle_diff_deg": float(np.abs(loc.angle_deg.values - q["angle"]).max()),
           "csv_max_abs_radius_diff_m": float(np.abs(loc.radius_m.values - q["dist_h"]).max())}
    worst = 0.0
    for i in np.random.default_rng(0).choice(n_tr, a.check, replace=False):
        z = np.load(CORPUS / "train" / f"{pars[i]['index']}.npz", allow_pickle=True)
        worst = max(worst, np.abs(z["room_sz"] - L[i]).max(), np.abs(z["pos_rcv"][0] - m[i]).max(),
                    np.abs(z["pos_src"][0] - s[i]).max(), abs(float(z["RT60"]) - rt[i]))
    chk.update(npz_checked=a.check, npz_max_abs_diff=float(worst))
    env = {k: {"min": float(v.min()), "max": float(v.max()),
               "q": [float(x) for x in np.quantile(v, [.001, .01, .05, .5, .95, .99, .999])]} for k, v in q.items()}
    flags = {k: args[k] for k in ("room_size_lims", "mic_zlim", "spk_zlim", "RT60_lim", "mic_wall_offset",
             "mic_edge_width", "min_dist_to_wall", "max_src_elevation_deg", "spk_arr_dist", "wall_abs_weights_lims",
             "attn_diff", "fs", "seed", "rir_nums", "restrict_src_to_inward_halfspace")}
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "envelope.json").write_text(json.dumps({"n_train": n_tr, "checks": chk, "flags": flags, "envelope": env}, indent=1))
    np.savez_compressed(EXP / "corpus_train_geometry.npz", **q)
    print(json.dumps(chk)); print(json.dumps(flags))
    for k, v in env.items():
        print(f"{k:20s} {v['min']:10.5f} {v['max']:10.5f}")


if __name__ == "__main__":
    main()
