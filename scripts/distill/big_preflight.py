#!/usr/bin/env python3
"""D-big pre-flight (EXPERIMENTS_DISTILL_BIG.md section 4). Writes <EXP>/preflight/preflight.json.

  teacher   locked model, dEchorate protocol, on the twin (`rir_target`) of the aligned T1-T3 pairs (ceilings) and
            of the G1 candidates (teacher-error filter input)
  filter    G1 teacher-error filter (big_data.filter_g1) -> pairs_train.csv
  sigma     sigma_d, sigma_c of the teacher on 2000 twin clips drawn equally from G1, G2, G3 training pairs
            (PairDataset balance_col='group', seed 7) -> <EXP>/sigma.pt
  sampling  1000 real draws of the training sampler (seed 2024) split over G1, G2, G3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LOCKED, TRAIN_NOISE, TRAIN_SPEECH, PairDataset, Taps, build_model, collate, features, load_state, transform  # noqa
from preflight import eval_tree  # noqa: E402
from big_data import EXP, TREES, filter_g1  # noqa: E402
from big_metrics import TEST_SETS, block, load_preds, set_metrics  # noqa: E402

OUT = EXP / "preflight"


def dump(obj):
    p = OUT / "preflight.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur.update(obj)
    p.write_text(json.dumps(cur, indent=1, default=float))
    print(json.dumps(obj, indent=1, default=float), flush=True)


def teacher(dev):
    eval_tree(TREES / "target_G1cand", OUT / "locked_on_target_G1cand", dev)
    eval_tree(TREES / "target_T", OUT / "locked_on_target_T", dev)
    df = load_preds(OUT / "locked_on_target_T" / "per_entry_preds.csv")
    res = {}
    for t in TEST_SETS:
        m = set_metrics(df, t, refs=False)
        res[t] = {k: m[k] for k in ("n_rirs", "raw_mae_deg", "raw_mae_deg_rir_median", "fold_mae_deg", "dist_mae_m",
                                    "edge_fraction", "corr_angle", "pair_order_acc", "n_pairs_compared",
                                    "n_positions", "within_mic_r", "within_mic_r_clip")}
    t3 = res["T3"]
    res["T3_thresholds"] = {"pair_order_acc": min(0.75, 0.8 * t3["pair_order_acc"]),
                            "within_mic_r": min(0.5, 0.75 * t3["within_mic_r"])}
    for t in ("T1", "T2"):
        res[f"{t}_thresholds"] = {"pair_order_acc": min(0.75, 0.8 * res[t]["pair_order_acc"]),
                                  "within_mic_r": min(0.5, 0.75 * res[t]["within_mic_r"])}
    dump({"teacher_ceilings_on_twin": res})


def sigma(dev, n=2000, batch=8):
    from torch.amp import autocast
    pairs = pd.read_csv(EXP / "pairs_train.csv")
    tf = transform()
    m = build_model(False)
    load_state(m, LOCKED)
    m = m.to(dev).eval()
    taps = Taps(m)
    ds = PairDataset(pairs, TRAIN_SPEECH, TRAIN_NOISE, seed=7, balance_col="group")
    dl = torch.utils.data.DataLoader(range(n), batch_size=batch, num_workers=2, prefetch_factor=1,
                                     collate_fn=lambda b: collate([ds[i] for i in b]))
    zs = zq = hs = hq = 0
    nz = nh = 0
    with torch.no_grad():
        for xt, xs, rp, a, r, k in dl:
            with autocast(dtype=torch.float16, device_type="cuda"):
                m(features(tf, xt.to(dev)), room_params=rp.to(dev))
            z, H = taps.z.double(), taps.H.double()
            zs, zq, nz = zs + z.sum(0), zq + (z * z).sum(0), nz + z.shape[0]
            hs, hq = hs + H.sum((0, 1, 2)), hq + (H * H).sum((0, 1, 2))
            nh += H.shape[0] * H.shape[1] * H.shape[2]
    sd = ((zq / nz - (zs / nz) ** 2).clamp_min(0)).sqrt().float().cpu()
    sc = ((hq / nh - (hs / nh) ** 2).clamp_min(0)).sqrt().float().cpu()
    groups = pd.Series([ds.group_of(i) for i in range(n)]).value_counts().sort_index().to_dict()
    torch.save({"sigma_d": sd, "sigma_c": sc, "n_clips": nz, "seed": 7, "groups": groups}, EXP / "sigma.pt")
    dump({"sigma": {"n_clips": int(nz), "clips_by_group": groups, "sigma_d_median": float(sd.median()),
                    "sigma_d_min": float(sd.min()), "sigma_d_max": float(sd.max()),
                    "sigma_c_median": float(sc.median()), "sigma_c_min": float(sc.min()),
                    "sigma_c_max": float(sc.max()), "file": str(EXP / "sigma.pt")}})


def sampling():
    pairs = pd.read_csv(EXP / "pairs_train.csv")
    ds = PairDataset(pairs, TRAIN_SPEECH, TRAIN_NOISE, seed=2024, balance_col="group")
    c = pd.Series([ds.group_of(k) for k in range(1000)]).value_counts().sort_index().to_dict()
    dump({"sampling_1000_draws_seed2024": c})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["teacher", "filter", "sigma", "sampling"])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for w in a.what:
        if w == "filter":
            filter_g1()
            dump({"counts": json.loads((EXP / "counts.json").read_text())})
        elif w == "sampling":
            sampling()
        else:
            {"teacher": teacher, "sigma": sigma}[w](a.device)


if __name__ == "__main__":
    main()
