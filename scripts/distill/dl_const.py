#!/usr/bin/env python3
"""Handoff 3, task 1: the training-source constant at every point of the learning curve (no GPU).

For every unit (run x array) of the learning curve, the run's training subset (k = 0: the fold's four training
sources, i.e. the k = 4 sources) gives a constant per room configuration and microphone: the median of the true
angles of the subset's sources at that position, over all measured RIRs (before the teacher filter; truth from
dl_ab.truth()). Applied to the fold's held-out RIRs of that array: const_raw = mean over RIRs of |constant - true|
(each RIR has one true angle, so this is the per-RIR-median raw error of the constant, the same statistic as D's
raw). Positions without a training-source angle are counted (n_missing) and left out.

Usage (repo root):  $PY scripts/distill/dl_const.py [--units reports/data-limit/lc_units.csv] [--tag ""]
Outputs: reports/data-limit/lc_const_units<tag>.csv, lc_const_curve<tag>.csv, learning_curve_const<tag>.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT  # noqa: E402
from cv_data import load_folds  # noqa: E402
from dl_ab import truth  # noqa: E402

OUT = PROJECT / "reports/data-limit"


def train_sources(name: str, fold: dict, subsets: dict) -> list[str]:
    if name in subsets:
        return subsets[name]
    return list(fold["train"])  # locked-f<k> (k = 0 uses the k = 4 sources), cv-f<k>-D@2500, lc-f<k>-n4


def const_raw(tr: pd.DataFrame, heldout: list[str], train: list[str], array: str) -> dict:
    c = tr[tr.source.isin(train)].groupby(["room", "mic"]).angle_deg.median().rename("c")
    h = tr[tr.source.isin(heldout) & (tr.array == array)].join(c, on=["room", "mic"])
    ok = h.c.notna()
    return {"const_raw": float((h.c[ok] - h.angle_deg[ok]).abs().mean()), "const_n_rirs": int(ok.sum()),
            "const_n_missing": int((~ok).sum())}


def build(units: pd.DataFrame, subsets: dict) -> pd.DataFrame:
    tr = truth()
    folds = {f["fold"]: f for f in load_folds()}
    rows = []
    for u in units.itertuples():
        f = folds[int(u.fold)]
        arr = u.unit.split("-")[1]
        tsrc = train_sources(u.name, f, subsets)
        rows.append({**u._asdict(), "train": "+".join(tsrc), **const_raw(tr, f["heldout"], tsrc, arr)})
    t = pd.DataFrame(rows).drop(columns=["Index"])
    t["D_minus_const"] = t.raw - t.const_raw
    return t


def curve(t: pd.DataFrame) -> pd.DataFrame:
    return t.groupby("n").agg(n_units=("raw", "size"), mean_raw=("raw", "mean"), sd_raw=("raw", "std"),
                              mean_const_raw=("const_raw", "mean"), sd_const_raw=("const_raw", "std"),
                              mean_D_minus_const=("D_minus_const", "mean"), sd_D_minus_const=("D_minus_const", "std"),
                              units_D_below_const=("D_minus_const", lambda x: int((x < 0).sum()))).reset_index()


def reading(c: pd.DataFrame) -> tuple[str, str]:
    """Fixed in advance: D's raw error averaged over units is >= 10 deg below the constant at every k >= 2."""
    sub = c[c.n >= 2]
    ok = bool(len(sub)) and bool((sub.mean_D_minus_const <= -10).all())
    det = "; ".join(f"k={int(r.n)} D {r.mean_raw:.1f}° vs const {r.mean_const_raw:.1f}° (D − const {r.mean_D_minus_const:+.1f}°)"
                    for r in c.itertuples())
    v = "the error drop goes BEYOND learning the angle range" if ok else "NOT shown that the error drop goes beyond learning the angle range"
    return v, det


def plot(c: pd.DataFrame, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
    for col, sd, lab, color in (("mean_raw", "sd_raw", "D (arm D, step 2 500)", "#257de0"),
                                ("mean_const_raw", "sd_const_raw", "training-source constant", "#8a8a8a")):
        ax.errorbar(c.n, c[col], yerr=c[sd], marker="o", capsize=3, color=color, label=lab, lw=1.6)
    ax.set_xlabel("number of training sources k (k = 0: locked model, constant from the k = 4 sources)")
    ax.set_ylabel("raw error (°), mean over units ± sd")
    ax.set_xticks(sorted(c.n.unique()))
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=str(OUT / "lc_units.csv"))
    ap.add_argument("--subsets", nargs="*", default=[str(OUT / "subsets.json")])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    subsets = {}
    for p in a.subsets:
        for r in json.loads(Path(p).read_text())["runs"]:
            subsets[r["name"]] = r["train"]
    t = build(pd.read_csv(a.units), subsets)
    c = curve(t)
    t.to_csv(OUT / f"lc_const_units{a.tag}.csv", index=False)
    c.to_csv(OUT / f"lc_const_curve{a.tag}.csv", index=False)
    plot(c, OUT / f"learning_curve_const{a.tag}.png", "Raw error against k: D and the matching training-source constant")
    v, det = reading(c)
    print(c.to_string(index=False))
    print(f"READING: {v}. {det}")
    print("missing positions:", int(t.const_n_missing.sum()))


if __name__ == "__main__":
    main()
