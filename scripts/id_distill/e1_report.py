#!/usr/bin/env python3
"""ID-distill E1 final report: reports/id-distill/e1.md from e1.py's unit tables and verdicts (run `e1.py tables` first).

Adds to e1_interim.md: the verdict lines at the top, a pooled table (all held-out RIRs of the six folds), the per-unit
differences behind the hypothesis criterion and D against L, the references, commands and W&B run names.
Pooled errors are clip-level means over all held-out RIRs of the six folds (each fold's pooled numbers weighted by its
clips); r and units correct are over the 12 units, as in the verdicts.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1 import ARMS, E1, REP, STEPS, folds, md, res  # noqa: E402


def pooled(get):
    rows = [get(f["fold"]) for f in folds()]
    n = sum(r["n_clips"] for r in rows)
    return {k: sum(r[k] * r["n_clips"] for r in rows) / n for k in ("raw_mae_deg", "fold_mae_deg", "dist_mae_m", "edge_fraction")} | {"n_rirs": sum(r["n_rirs"] for r in rows)}


def main():
    t = pd.read_csv(REP / "e1/unit_table.csv")
    V = json.loads((REP / "e1/verdicts.json").read_text())
    assert all(a in V for a in ARMS), "not all 12 units of both arms are in"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REP).stdout.strip()

    def line(a):
        v, h = V[a], V[a]["hypothesis"]
        crit = "; ".join(f"{k}: {'met' if c['met'] else 'NOT met'} ({c['value']})" for k, c in v["criteria"].items())
        return (f"- **Arm {a}, framework: {v['framework']}.** {crit}.\n"
                f"- **Arm {a}, teacher-noise hypothesis: {'supported' if h['supported'] else 'not supported'}.** Mean within-mic r {h['mean_r']:+.3f} against {h['cv_mean_r']:+.3f} in the cross-validation "
                f"(gain {h['gain']:+.3f}, needed ≥ +0.15); units correct {h['units_correct']}/12 against {h['cv_units_correct']}/12; r higher in {h['units_higher']} units, lower in {h['units_lower']}.")
    dl = V["D_vs_L"]
    top = ["# E1: new sources in known rooms (dEchorate ID), arms D and L, six folds\n",
           f"Plan: `EXPERIMENTS_ID_DISTILL.md`, stage 4 with amendments B1 and B4. Judged checkpoint: step {STEPS}. Verdict rules as written in the plan and coded in `scripts/id_distill/e1.py` before any result (commit ea6c899).\n",
           "## Verdicts\n", line("D"), line("L"),
           f"- **Hypothesis (either arm): {V['hypothesis']}.**",
           f"- **D against L: {dl['verdict']}.** D's r higher in {dl['units_D_higher']} of 12 units, L's in {dl['units_L_higher']}; mean difference D − L {dl['mean_difference']:+.3f} (needed: ≥ 9 units and ≥ 0.2).", ""]

    # pooled
    P = []
    z = lambda k, key: res(k, "locked", 0)[key]["pooled"]  # noqa: E731
    for name, get, rk, ck in [("locked model, zero-shot (measured, clamped)", lambda k: z(k, "heldout"), "locked_r", "locked_correct"),
                              ("locked model on the HT twins (ceiling)", lambda k: z(k, "teacher_twin"), "twin_r", "twin_correct")] + \
                             [(f"arm {a}", (lambda a: lambda k: res(k, a, STEPS)["heldout"]["pooled"])(a), f"{a}_r", f"{a}_correct") for a in ARMS]:
        p = pooled(get)
        P.append(dict(what=name, rirs=p["n_rirs"], raw=p["raw_mae_deg"], fold=p["fold_mae_deg"], dist=p["dist_mae_m"], edge=p["edge_fraction"], r=t[rk].mean(), correct=f"{int(t[ck].astype(bool).sum())}/12"))
    for a in ARMS:
        P.append(dict(what=f"arm {a} in the cross-validation (other test set, see stage3.md)", r=t[f"cv_{a}_r"].mean(), raw=t[f"cv_{a}_raw"].mean(), correct=f"{int(t[f'cv_{a}_correct'].sum())}/12"))
    c = [res(f["fold"], "locked", 0)["trainsrc_const"]["pooled"] for f in folds()]
    P.append(dict(what="training-source constant (RIRs with a constant)", rirs=sum(x["n_rirs"] for x in c), raw=sum(x["raw_mae_deg"] * x["n_rirs"] for x in c) / sum(x["n_rirs"] for x in c),
                  dist=sum(x["dist_mae_m"] * x["n_rirs"] for x in c) / sum(x["n_rirs"] for x in c)))
    P = pd.DataFrame(P)
    pc = [("", "what", None), ("RIRs", "rirs", ".0f"), ("raw (°)", "raw", ".1f"), ("folded (°)", "fold", ".1f"), ("distance (m)", "dist", ".2f"), ("edge", "edge", ".3f"), ("mean within-mic r (12 units)", "r", "+.3f"), ("units correct", "correct", None)]
    pooled_md = ["## Pooled over the six folds\n", "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, seed 42; clip-level means. The cross-validation row gives the mean of its unit numbers (its raw is a mean over units).\n", md(P, pc), ""]

    # per-unit differences
    D = t[["unit", "heldout", "twin_r"]].copy()
    for a in ARMS:
        D[f"{a}_r"], D[f"cv_{a}_r"], D[f"{a}_gain"] = t[f"{a}_r"], t[f"cv_{a}_r"], t[f"{a}_r"] - t[f"cv_{a}_r"]
        D[f"{a}_correct"], D[f"cv_{a}_correct"] = t[f"{a}_correct"].astype(bool), t[f"cv_{a}_correct"].astype(bool)
    D["D_minus_L"] = t.D_r - t.L_r
    dc = [("unit", "unit", None), ("held out", "heldout", None), ("twin r", "twin_r", "+.2f")] + [x for a in ARMS for x in ((f"{a} r", f"{a}_r", "+.2f"), (f"{a} r in CV", f"cv_{a}_r", "+.2f"), (f"{a} gain", f"{a}_gain", "+.2f"),
                                                                                         (f"{a} correct", f"{a}_correct", None), (f"{a} correct in CV", f"cv_{a}_correct", None))] + [("D − L r", "D_minus_L", "+.2f")]
    diff_md = ["## Per-unit differences (hypothesis criterion, D against L)\n", md(D, dc), ""]

    interim = (REP / "e1_interim.md").read_text().split("\n", 1)[1]
    runs = []
    for f in folds():
        for a in ARMS:
            n = len(list((E1 / f"f{f['fold']}/_interrupted").glob(f"{a}-*"))) if (E1 / f"f{f['fold']}/_interrupted").exists() else 0
            runs.append(f"e1-f{f['fold']}-{a}" + (f" (W&B id e1-f{f['fold']}-{a}-r{n + 1}; the interrupted attempt is e1-f{f['fold']}-{a})" if n else ""))
    tail = ["## Unit tables (from `e1_interim.md`)\n", interim, "## Runs, commands, commit\n",
            "- W&B project `rec-rir-localization`, group `id-distill`: " + ", ".join(runs) + ".",
            "- Training: `scripts/distill/train_distill.py --arm {D,L} --pairs <EXP>/e1/f<k>/pairs_train.csv --heldout Sa Sb --allow-s8 --steps 5000 --ckpt-every 2500 --sigma <EXP>/sigma_HT.pt` "
            "(micro-batch 2 × 2 accumulation = effective batch 4, AdamW lr 1e-4 cosine to 1e-6, seed 2024); run by `scripts/id_distill/e1.py queue`, one run per GPU on 2× RTX 6000 Ada.",
            "- Evaluation and tables: `scripts/id_distill/e1.py` (`refs`, `report`, `tables`); this file: `scripts/id_distill/e1_report.py`. Per-RIR predictions: `/storage/reie/experiments/id-distill/e1/f<k>/<arm>/evals/step<N>/`.",
            f"- Teacher and starting point: locked `best.tar`. Report generated at commit {commit}.", ""]
    (REP / "e1.md").write_text("\n".join(top + pooled_md + diff_md + tail))
    print("\n".join(top))


if __name__ == "__main__":
    main()
