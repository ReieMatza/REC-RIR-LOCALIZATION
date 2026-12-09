#!/usr/bin/env python3
"""Distill-CV evaluation (reports/distill-cv/EXPERIMENTS_DISTILL_CV.md, section 4).

Per checkpoint of a fold-k run, into <out>/results.json (dEchorate protocol: 20 clips per RIR, SNR 20 dB, seed 42,
validation speech quick, train noise; scripts/eval_but.py):
  heldout     all measured A0/A1 RIRs of the fold's two held-out sources; per unit A0, A1 and pooled: clip-level
              raw / folded / distance MAE, per-RIR-median raw MAE, edge fraction, r(angle), r(distance), pairwise
              order accuracy, within-microphone r (per-RIR medians; big_metrics.order_and_within), per source;
              unit_correct = more than half of the microphone positions order the two sources correctly
  arrayswap   the same RIRs with the metadata swapped between arrays (A0_Mk <-> A1_M(k+5))
  trainsrc_const  the training-source constant per position (median label of the fold's filtered training pairs
              at that room x microphone) on the held-out RIRs: raw and distance MAE per unit
  train_memo  measured A0/A1 RIRs of the fold's training sources, 5 clips per RIR (memorisation check)
  synth_1000  first 1000 clips of the cached C2 synthetic test set
Per fold, once (<EXP>/f<k>/step0/results.json): the same blocks for the locked model, from the D-big step-0
predictions (same protocol, all non-S8 A0/A1 RIRs; train_memo there uses 20 clips), plus teacher_twin = the
locked model on the twin of the held-out aligned pairs (ceiling).
Commands:  step0 [--folds 1 2 ...];  one --fold k --arm A --ckpt P --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from big_eval import dech  # noqa: E402
from big_metrics import _rir, order_and_within  # noqa: E402
from cv_data import EXP, TREES, TWIN_PREDS, load_folds  # noqa: E402
from eval_distill import synth  # noqa: E402
from scripts.twin_adapt.eval_ckpt import block, load_preds  # noqa: E402

BIG_STEP0 = Path("/storage/reie/experiments/distill-big/step0")
UNITS = ("A0", "A1", "pooled")


def fold_info(k: int) -> dict:
    return next(f for f in load_folds() if f["fold"] == k)


def _unit(df, u):
    return df if u == "pooled" else df[df.array == u]


def unit_metrics(df: pd.DataFrame) -> dict:
    out = {}
    for u in UNITS:
        s = _unit(df, u)
        b = {k: v for k, v in block(s).items() if not k.startswith("const_")}
        b.update(order_and_within(s))
        b["unit_correct"] = bool(b["pair_order_acc"] > 0.5) if b["n_pairs_compared"] else None
        b["by_source"] = {src: {k: v for k, v in block(v_).items() if not k.startswith("const_")}
                          for src, v_ in s.groupby("source")}
        out[u] = b
    return out


def plain(df: pd.DataFrame) -> dict:
    return {u: {k: v for k, v in block(_unit(df, u)).items() if not k.startswith("const_")} for u in UNITS}


def trainsrc_const(df: pd.DataFrame, k: int) -> dict:
    """Training-source constant per position on the held-out RIRs (per-RIR truth)."""
    tr = pd.read_csv(EXP / f"f{k}" / "pairs_train.csv")
    tr["pos"] = tr.room + "/" + tr.mic
    c = tr.groupby("pos").agg(ca=("angle_deg", "median"), cr=("radius_m", "median"))
    g = _rir(df).join(c, on="pos")
    g["array"] = g.mic.str.split("_").str[0]
    out = {}
    for u in UNITS:
        s = g if u == "pooled" else g[g.array == u]
        ok = s.ca.notna()
        out[u] = {"raw_mae_deg": float((s.ca[ok] - s.t[ok]).abs().mean()),
                  "dist_mae_m": float((s.cr[ok] - s.tr[ok]).abs().mean()), "n_rirs": int(ok.sum()),
                  "n_rirs_without_constant": int((~ok).sum())}
    return out


def heldout_of(df, f):
    s = df[df.source.isin(f["heldout"]) & df.array.isin(["A0", "A1"])]
    assert set(s.source) == set(f["heldout"]), (set(s.source), f["heldout"])
    return s


def evaluate(k: int, arm: str, ckpt: Path, out: Path, dev: str) -> dict:
    f = fold_info(k)
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    res.update(arm=arm, fold=k, heldout_sources=f["heldout"], train_sources=f["train"], ckpt=str(ckpt))
    save = lambda: rp.write_text(json.dumps(res, indent=1, default=float))  # noqa: E731
    if "heldout" not in res:
        df = heldout_of(load_preds(dech(ckpt, TREES / f"f{k}" / "heldout", out / "heldout_normal", "normal", dev)), f)
        res["heldout"] = unit_metrics(df)
        res["trainsrc_const"] = trainsrc_const(df, k)
        save()
    if "arrayswap" not in res:
        df = heldout_of(load_preds(dech(ckpt, TREES / f"f{k}" / "heldout", out / "heldout_arrayswap", "arrayswap", dev)), f)
        res["arrayswap"] = unit_metrics(df)
        save()
    if "train_memo" not in res:
        df = load_preds(dech(ckpt, TREES / f"f{k}" / "train", out / "train_normal", "normal", dev, clips=5))
        assert set(df.source) == set(f["train"])
        res["train_memo"] = plain(df)
        save()
    if "synth_1000" not in res:
        res["synth_1000"] = synth("L", ckpt, dev, 1000)
        save()
    return res


def step0(folds=None):
    """Locked-model references per fold, without a GPU (D-big step-0 predictions + the teacher-on-twin run)."""
    big = json.loads((BIG_STEP0 / "results.json").read_text())
    norm = load_preds(BIG_STEP0 / "meas_normal" / "per_entry_preds.csv")
    swap = load_preds(BIG_STEP0 / "meas_arrayswap" / "per_entry_preds.csv")
    twin = load_preds(TWIN_PREDS)
    for f in load_folds():
        k = f["fold"]
        if folds and k not in folds:
            continue
        h = heldout_of(norm, f)
        res = {"arm": "locked", "fold": k, "heldout_sources": f["heldout"], "train_sources": f["train"], "ckpt": "locked best.tar",
               "source_of_predictions": str(BIG_STEP0)}
        res["heldout"] = unit_metrics(h)
        res["trainsrc_const"] = trainsrc_const(h, k)
        res["arrayswap"] = unit_metrics(heldout_of(swap, f))
        res["train_memo"] = plain(norm[norm.source.isin(f["train"]) & norm.array.isin(["A0", "A1"])])
        res["teacher_twin"] = unit_metrics(heldout_of(twin, f))
        res["synth_1000"] = big["synth_1000"]
        o = EXP / f"f{k}" / "step0"
        o.mkdir(parents=True, exist_ok=True)
        (o / "results.json").write_text(json.dumps(res, indent=1, default=float))
        u = res["heldout"]
        print(f"fold {k} {f['heldout']}: locked " + "; ".join(
            f"{x} order {u[x]['pair_order_acc']:.2f} r {u[x]['within_mic_r']:+.2f} raw {u[x]['raw_mae_deg']:.1f}" for x in UNITS)
            + " | teacher twin " + "; ".join(
            f"{x} order {res['teacher_twin'][x]['pair_order_acc']:.2f} r {res['teacher_twin'][x]['within_mic_r']:+.2f}" for x in UNITS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["step0", "one"])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--arm")
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.cmd == "step0":
        step0(a.folds)
    else:
        r = evaluate(a.fold, a.arm, Path(a.ckpt), Path(a.out), a.device)
        print(json.dumps({u: {k: r["heldout"][u][k] for k in ("raw_mae_deg", "pair_order_acc", "within_mic_r", "unit_correct")}
                          for u in UNITS}, indent=1, default=float))


if __name__ == "__main__":
    main()
