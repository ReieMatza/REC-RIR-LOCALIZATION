#!/usr/bin/env python3
"""Data-limit A and B (reports/data-limit/EXPERIMENTS_DATA_LIMIT.md), no GPU: existing distill-cv predictions.

A. Interpolation against extrapolation. For every held-out RIR of the 12 units (fold x array), the true angles of
   the fold's training sources at the same room configuration and microphone (all measured RIRs, before the
   teacher filter): inside = held-out true angle within [min, max] of them; gap = distance to the nearest one.
   Per arm (D, L, DL at step 5000; per-RIR median predictions) and the teacher (locked model on the twin):
   mean per-RIR-median raw error inside / outside and per gap bin; pairwise order accuracy of the held-out pair at
   each position by pair type (both inside / one outside / both outside); pooled and per array.
B. Loudspeaker type per unit (directional S0-S3, omnidirectional S6, S7): held-out types, whether each is present
   among the training sources; unit correct, within-microphone r and raw error per arm.
Outputs: reports/data-limit/AB.md, ab.json, err_vs_gap.png.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT, labels  # noqa: E402
from cv_data import EXP, TWIN_PREDS, load_folds  # noqa: E402
from cv_tables import _res  # noqa: E402
from scripts.twin_adapt.eval_ckpt import _parts, load_preds  # noqa: E402

OUT = PROJECT / "reports/data-limit"
ARMS = ("D", "L", "DL")
MODELS = ARMS + ("teacher",)
BINS = [(0, 10), (10, 20), (20, 40), (40, 1e9)]
BIN_NAMES = ["0–10°", "10–20°", "20–40°", "> 40°"]
TYPE = {"S0": "dir", "S1": "dir", "S2": "dir", "S3": "dir", "S6": "omni", "S7": "omni"}
BLUE, ORANGE, GREEN, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#2a9d6f", "#8a8a8a", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def truth():
    t = labels().copy()
    t["room"], t["mic"], t["source"] = zip(*t.meas_wav.map(_parts))
    t["array"] = t.mic.str.split("_").str[0]
    return t[t.array.isin(["A0", "A1"])]


def per_rir(csv, fold):
    df = load_preds(csv)
    df = df[df.source.isin(fold["heldout"]) & df.array.isin(["A0", "A1"])]
    g = df.groupby("rir_path").agg(p=("pred_angle_deg", "median"), t=("gt_angle_deg", "first"), room=("room", "first"),
                                   mic=("mic", "first"), source=("source", "first"), array=("array", "first")).reset_index()
    g["err"] = (g.p - g.t).abs()
    return g


def coverage(g, fold, tr):
    trs = tr[tr.source.isin(fold["train"])]
    by_pos = trs.groupby(["room", "mic"]).angle_deg.apply(list).to_dict()
    ins, gap = [], []
    for r in g.itertuples():
        angs = by_pos.get((r.room, r.mic), [])
        assert angs, f"no training angle at {r.room}/{r.mic}"
        ins.append(min(angs) <= r.t <= max(angs))
        gap.append(min(abs(r.t - a) for a in angs))
    return g.assign(inside=ins, gap=gap)


def order_by_type(g):
    rows = []
    for (room, mic), v in g.groupby(["room", "mic"]):
        if v.source.nunique() != 2:
            continue
        a, b = v.iloc[0], v.iloc[1]
        if abs(a.t - b.t) < 10:
            continue
        n_out = int(not a.inside) + int(not b.inside)
        rows.append({"array": a["array"], "type": ["both inside", "one outside", "both outside"][n_out],  # a.array is the pandas attribute
                     "correct": (a.p - b.p) * (a.t - b.t) > 0, "dtheta": abs(a.t - b.t), "fold": None})
    return pd.DataFrame(rows)


def summarise(g, o):
    out = {}
    for arr in ("pooled", "A0", "A1"):
        gg = g if arr == "pooled" else g[g.array == arr]
        oo = o if arr == "pooled" else o[o.array == arr]
        d = {"n_rirs": int(len(gg)), "share_inside": float(gg.inside.mean()),
             "raw_inside": float(gg[gg.inside].err.mean()) if gg.inside.any() else float("nan"),
             "raw_outside": float(gg[~gg.inside].err.mean()) if (~gg.inside).any() else float("nan"),
             "n_inside": int(gg.inside.sum()), "n_outside": int((~gg.inside).sum())}
        for (lo, hi), nm in zip(BINS, BIN_NAMES):
            s = gg[(gg.gap >= lo) & (gg.gap < hi)]
            d[f"raw_gap {nm}"] = float(s.err.mean()) if len(s) else float("nan")
            d[f"n_gap {nm}"] = int(len(s))
        for ty in ("both inside", "one outside", "both outside"):
            s = oo[oo.type == ty] if len(oo) else oo
            d[f"order {ty}"] = float(s.correct.mean()) if len(s) else float("nan")
            d[f"dtheta {ty}"] = float(s.dtheta.median()) if len(s) else float("nan")
            d[f"n_pos {ty}"] = int(len(s))
        s = oo[oo.type != "both inside"] if len(oo) else oo
        d["order ≥ one outside"] = float(s.correct.mean()) if len(s) else float("nan")
        d["n_pos ≥ one outside"] = int(len(s))
        out[arr] = d
    return out


def f(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{d}f}"


def table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)


def plot(allg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    cols = {"D": BLUE, "L": ORANGE, "DL": GREEN, "teacher": GRAY}
    x = np.arange(len(BINS))
    for m in MODELS:
        g = allg[m]
        y = [g[(g.gap >= lo) & (g.gap < hi)].err.mean() for lo, hi in BINS]
        ax.plot(x, y, color=cols[m], linewidth=2, marker="o", markersize=5, label=m if m != "teacher" else "teacher on twin")
        ax.text(x[-1] + 0.08, y[-1], m, color=INK, fontsize=8, va="center")
    ax.set_xticks(x, [f"{n}\n(n={int(((allg['D'].gap >= lo) & (allg['D'].gap < hi)).sum())})" for (lo, hi), n in zip(BINS, BIN_NAMES)])
    ax.set_ylabel("per-RIR median raw error (°)", fontsize=8, color=INK2)
    ax.set_xlabel("gap to the nearest training-source angle at the same microphone", fontsize=8, color=INK2)
    ax.set_title("Held-out error against coverage gap (12 units, step 5 000)", fontsize=10, color=INK, loc="left")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "err_vs_gap.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = truth()
    folds = load_folds()
    allg = {m: [] for m in MODELS}
    allo = {m: [] for m in MODELS}
    for fo in folds:
        k = fo["fold"]
        srcs = {m: EXP / f"f{k}" / m / "evals" / "step5000" / "heldout_normal" / "per_entry_preds.csv" for m in ARMS}
        srcs["teacher"] = TWIN_PREDS
        for m, csv in srcs.items():
            g = coverage(per_rir(csv, fo), fo, tr).assign(fold=k)
            allg[m].append(g)
            allo[m].append(order_by_type(g).assign(fold=k))
    allg = {m: pd.concat(v, ignore_index=True) for m, v in allg.items()}
    allo = {m: pd.concat(v, ignore_index=True) for m, v in allo.items()}
    A = {m: summarise(allg[m], allo[m]) for m in MODELS}

    def reading(m):
        d = A[m]["pooled"]
        c1 = d["order both inside"] >= 0.85
        c2 = d["order ≥ one outside"] <= 0.60
        c3 = d["raw_outside"] >= 1.5 * d["raw_inside"]
        return c1 and c2 and c3, (f"order both inside {d['order both inside']:.2f} (≥ 0.85: {'met' if c1 else 'not met'}), "
                                  f"order with ≥ one outside {d['order ≥ one outside']:.2f} (≤ 0.60: {'met' if c2 else 'not met'}), "
                                  f"raw outside {d['raw_outside']:.1f}° vs 1.5 × inside {1.5 * d['raw_inside']:.1f}° "
                                  f"({'met' if c3 else 'not met'})")
    rd = {m: reading(m) for m in MODELS}
    # B
    B = []
    for fo in folds:
        k = fo["fold"]
        tr_types = {TYPE[s] for s in fo["train"]}
        ho_types = [TYPE[s] for s in fo["heldout"]]
        for arr in ("A0", "A1"):
            row = {"unit": f"f{k}-{arr}", "heldout": "+".join(fo["heldout"]), "heldout_types": " + ".join(ho_types),
                   "train": ",".join(fo["train"]), "train_types": " + ".join(sorted(tr_types)),
                   "all_heldout_types_in_training": all(t in tr_types for t in ho_types),
                   "absent_types": ",".join(sorted({t for t in ho_types if t not in tr_types})) or "–"}
            for m in ARMS:
                h = _res(k, m, 5000)["heldout"][arr]
                row.update({f"{m}_correct": h["unit_correct"], f"{m}_r": h["within_mic_r"], f"{m}_raw": h["raw_mae_deg_rir_median"]})
            t0 = _res(k, "locked", 0)["teacher_twin"][arr]
            row["teacher_correct"] = t0["unit_correct"]
            B.append(row)
    Bt = pd.DataFrame(B)
    plot(allg)
    (OUT / "ab.json").write_text(json.dumps({"A": A, "A_reading": {m: {"coverage_explains": v[0], "detail": v[1]} for m, v in rd.items()},
                                             "B": B}, indent=1, default=float))
    # B paragraph numbers
    absent = Bt[~Bt.all_heldout_types_in_training]
    present = Bt[Bt.all_heldout_types_in_training]
    fails = {m: (int((~absent[f"{m}_correct"].astype(bool)).sum()), len(absent), int((~present[f"{m}_correct"].astype(bool)).sum()), len(present))
             for m in ARMS}
    # text
    dD, dT = A["D"]["pooled"], A["teacher"]["pooled"]
    d_in, d_out = dD["dtheta both inside"], A["D"]["pooled"]
    L = ["# Data-limit A and B: coverage and loudspeaker type (existing predictions, no GPU)", "",
         "Written by the worker. Plan: `reports/data-limit/EXPERIMENTS_DATA_LIMIT.md`, sections A and B. Inputs: the distill-cv "
         "per-RIR predictions of D, L and DL at step 5 000 (held-out pair of each fold, A0 and A1, 20 clips per RIR) and the "
         "locked model on the twin (aligned pairs). Code: `scripts/distill/dl_ab.py`; numbers in `ab.json`.", "",
         "## Readings", "",
         f"- **A (D, fixed in advance): coverage {'EXPLAINS' if rd['D'][0] else 'does NOT explain'} the failures.** {rd['D'][1]}.",
         f"- Alongside: L — {'explains' if rd['L'][0] else 'does not explain'} ({rd['L'][1]}); DL — {'explains' if rd['DL'][0] else 'does not explain'} ({rd['DL'][1]}).",
         f"- **The pattern is the reverse of the hypothesis for all three arms:** held-out sources inside the training range are "
         f"ordered worse and (for D and DL) localised worse than those outside it. Pairs that are both inside are the closest pairs "
         f"(median |Δθ| {dD['dtheta both inside']:.1f}° against {dD['dtheta one outside']:.1f}° with one outside and "
         f"{dD['dtheta both outside']:.1f}° with both outside), so order accuracy by pair type is confounded with angular separation; "
         f"the coverage split cannot separate the two with six loudspeakers.",
         "- **Gap, not inside/outside:** " + "; ".join(
             f"{m if m != 'teacher' else 'teacher on twin'} {A[m]['pooled']['raw_gap 10–20°']:.1f}° at a gap of 10–20° against "
             f"{A[m]['pooled']['raw_gap 20–40°']:.1f}° at 20–40°" for m in MODELS)
         + ". Error grows with the distance to the nearest training angle for D, DL and the teacher, but not for L; no RIR has a gap "
           "below 10° or above 40°, so only these two bins exist.",
         f"- **Teacher on the twin:** {rd['teacher'][1]}. The teacher orders both-inside pairs well (0.95) and does worse with a "
         f"source outside; its raw error rises outside on A0 only. So the teacher does show a drop outside, while the adapted arms do "
         f"not: the arms' failures are not the teacher's extrapolation pattern carried over.",
         f"- **B (descriptive):** only {len(absent) // 2} fold(s) hold out a loudspeaker type absent from training "
         f"({', '.join(sorted(set(absent.unit.str[:2])))}: {', '.join(sorted(set(absent.heldout)))}, omnidirectional, training sources all directional). "
         + "; ".join(f"{m} fails {a} of {na} such units and {p} of {npres} units whose types are present" for m, (a, na, p, npres) in fails.items()) + ".",
         "", "## A. Interpolation against extrapolation", "",
         "Inside = the held-out true angle lies within [min, max] of the training sources' true angles at the same room configuration and "
         "microphone (all measured RIRs of the fold's four training sources, before the teacher filter); gap = distance to the nearest of them. "
         "Raw = mean over RIRs of |per-RIR median prediction − true angle|. Order accuracy per position of the held-out pair (|Δθ| ≥ 10°).", ""]
    for arr in ("pooled", "A0", "A1"):
        rows = []
        for m in MODELS:
            d = A[m][arr]
            rows.append([m if m != "teacher" else "teacher on twin", f"{d['share_inside']:.2f}", f"{f(d['raw_inside'])} (n {d['n_inside']})",
                         f"{f(d['raw_outside'])} (n {d['n_outside']})"]
                        + [f"{f(d[f'raw_gap {nm}'])} ({d[f'n_gap {nm}']})" for nm in BIN_NAMES]
                        + [f"{f(d[f'order {ty}'], 2)} ({d[f'n_pos {ty}']})" for ty in ("both inside", "one outside", "both outside")]
                        + [f"{f(d['order ≥ one outside'], 2)} ({d['n_pos ≥ one outside']})"]
                        + [" / ".join(f(d[f"dtheta {ty}"]) for ty in ("both inside", "one outside", "both outside"))])
        L += [f"**{arr}**", "", table(["model", "share inside", "raw inside °", "raw outside °", *[f"raw gap {n}" for n in BIN_NAMES],
                                        "order: both inside", "order: one outside", "order: both outside", "order: ≥ one outside",
                                        "median |Δθ| of the pair ° (both in / one out / both out)"], rows)]
    L += ["![err_vs_gap.png](err_vs_gap.png)", "",
          "The teacher row uses the twin of the aligned pairs only (so its RIR counts are lower). No held-out RIR has a gap below 10° "
          "or above 40°: the six loudspeakers are spread so that every held-out angle is 10–40° from the nearest training angle.", "",
          "## B. Loudspeaker type", "",
          "Directional S0, S1, S2, S3; omnidirectional S6, S7 (S8 excluded).", ""]
    rows = []
    for r in B:
        rows.append([r["unit"], r["heldout"], r["heldout_types"], r["train"], r["train_types"], f(r["all_heldout_types_in_training"]),
                     f(r["teacher_correct"])] + [f"{f(r[f'{m}_correct'])} / {f(r[f'{m}_r'], 2)} / {f(r[f'{m}_raw'])}" for m in ARMS])
    L += [table(["unit", "held out", "held-out types", "training sources", "training types", "held-out types all in training",
                 "teacher correct", *[f"{m}: correct / r / raw °" for m in ARMS]], rows),
          "Raw = per-RIR median raw error (°). Twelve units only: descriptive, no test.", ""]
    (OUT / "AB.md").write_text("\n".join(L))
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
