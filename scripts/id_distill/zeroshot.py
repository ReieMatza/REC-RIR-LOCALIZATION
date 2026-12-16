#!/usr/bin/env python3
"""ID-distill stage 1.4: locked model, zero-shot, on the ID twins and the ID measured RIRs (evaluation only).

  trees    /storage/reie/data/id-distill-eval/{dechorate,but}_{meas,twin}: symlinks to the ID RIRs of the existing trees
           (meas = the measured RIR as in all earlier evaluations; twin = the original `exact` twin.wav)
  run      scripts/eval_but.run through distill/big_eval.dech: 20 clips per RIR, SNR 20 dB, seed 42, validation speech quick,
           train noise. Both trees of a dataset list the same RIRs in the same order, so they get the same speech and noise.
  metrics  <EXP>/zeroshot/results.json and zeroshot_per_rir.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/distill"))
EXP = Path("/storage/reie/experiments/id-distill")
DATA = Path("/storage/reie/data")
TREES = DATA / "id-distill-eval"
OUT = EXP / "zeroshot"
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
NAME = {"dEchorate": "dechorate", "BUT": "but"}


def selected():
    d = pd.read_csv(EXP / "candidates.csv", keep_default_na=False, na_values=["nan"])
    assert d.only_R11_R12.sum() == 0, "candidates failing only R11/R12 exist: evaluate them as a separate set"
    return d[d.ID == 1]


def trees():
    for (ds, tree), g in selected().groupby(["dataset", "tree"]):
        for kind, root in (("meas", DATA / tree), ("twin", DATA / f"{tree}-twin/exact")):
            out = TREES / f"{NAME[ds]}_{kind}"
            for rel in g.rel:
                (out / rel).mkdir(parents=True, exist_ok=True)
                for f in ("rotated_metadata.json", "RIR"):
                    src = root / rel / f
                    assert src.exists(), src
                    if not (out / rel / f).exists():
                        os.symlink(src.resolve(), out / rel / f)
    for t in sorted(TREES.iterdir()):
        print(t, len(list(t.rglob("rotated_metadata.json"))))


def run(dev):
    from big_eval import dech
    for ds in ("but", "dechorate"):
        for kind in ("twin", "meas"):
            dech(LOCKED, TREES / f"{ds}_{kind}", OUT / f"{ds}_{kind}", "normal", dev)


def load(ds, kind, sel):
    df = pd.read_csv(OUT / f"{NAME[ds]}_{kind}" / "per_entry_preds.csv")
    s = sel[sel.dataset == ds]
    tree = TREES / f"{NAME[ds]}_{kind}"
    key = {}
    for rel in s.rel:
        for w in (tree / rel / "RIR").resolve().glob("*.wav"):
            key[str(w)] = rel
    df["rel"] = df.rir_path.map(lambda p: key[os.path.normpath(p)])
    df = df.merge(s[["rel", "dataset", "room", "array", "mic", "source", "angle", "dist_h", "RT60", "rt60_in_corpus"]], on="rel", suffixes=("_ev", ""))
    n = df.groupby("rel").size()
    assert len(n) == len(s) and (n == 20).all(), (len(n), len(s), n.min())
    assert (df.gt_angle_deg - df.angle).abs().max() <= 1.0, (df.gt_angle_deg - df.angle).abs().max()
    return df


def block(df):
    from big_metrics import order_and_within
    from scripts.twin_adapt.eval_ckpt import block as b
    r = {k: v for k, v in b(df).items() if not k.startswith("const_")}
    r.update(order_and_within(df))
    return r


def metrics():
    sel, res, rows = selected(), {}, []
    for kind in ("twin", "meas"):
        p = {ds: load(ds, kind, sel) for ds in NAME}
        a = pd.concat(p.values(), ignore_index=True)
        r = {"pooled": block(a)}
        for ds, df in p.items():
            r[ds] = block(df)
        de, bu = p["dEchorate"], p["BUT"]
        for k, v in de.groupby("array"):
            r[f"dEchorate {k}"] = block(v)
        for k, v in de.groupby("source"):
            r[f"dEchorate {k}"] = block(v)
        for (k, s), v in de.groupby(["array", "source"]):
            r[f"dEchorate {k} {s}"] = block(v)
        for k, v in de.groupby("room"):
            r[f"{k}"] = block(v)
        for k, v in de.groupby("rt60_in_corpus"):
            r[f"dEchorate RT60 {'inside' if k else 'below'} corpus range"] = block(v)
        r["dEchorate without S8"] = block(de[de.source != "S8"])
        for k, v in bu.groupby("room"):
            r[k] = block(v)
        for (k, s), v in bu.groupby(["room", "source"]):
            r[f"{k} {s}"] = block(v)
        res[kind] = r
        g = a.groupby(["dataset", "rel"]).agg(pred_angle=("pred_angle_deg", "median"), gt_angle=("gt_angle_deg", "first"),
                                             pred_dist=("pred_radius_m", "median"), gt_dist=("gt_radius_m", "first"),
                                             clip_raw_mae=("pred_angle_deg", lambda x: float((x - a.loc[x.index, "gt_angle_deg"]).abs().mean())))
        rows.append(g.reset_index().assign(input=kind))
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    pd.concat(rows).to_csv(OUT / "zeroshot_per_rir.csv", index=False, float_format="%.4f")
    for kind, r in res.items():
        print("==", kind)
        for k, v in r.items():
            print(f"{k:42s} n{v['n_rirs']:4d} raw {v['raw_mae_deg']:6.2f} fold {v['fold_mae_deg']:6.2f} dist {v['dist_mae_m']:.2f} "
                  f"edge {v['edge_fraction']:.2f} r {v['corr_angle']:+.2f} order {v['pair_order_acc']:.2f} rw {v['within_mic_r']:+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["trees", "run", "metrics"])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"trees": trees, "run": lambda: run(a.device), "metrics": metrics}[a.cmd]()
