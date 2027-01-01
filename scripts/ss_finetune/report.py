#!/usr/bin/env python3
"""F1 report: reading and guard (coded before any result, as in the plan), then the tables -> reports/soundspaces/F1.md, F/f1_metrics.json.

On the measured 685 RIRs, d = raw(F-ctrl) - raw(F-mix), clip-level mean; halved = edge(F-mix) <= edge(F-ctrl) / 2:
  HELPS d >= 10 and halved; PARTIAL 5 <= d < 10, or d >= 10 without halving; NO otherwise. Guard: synthetic angle error of F-mix <= 21.56 deg, else INVALID for the paper.
The interval on d (descriptive) is a bootstrap over the microphone positions (configuration x microphone), 2 000 draws.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402

S, MODELS, LIMIT = E.S, {"locked": "locked", "fctrl": "F-ctrl", "fmix": "F-mix"}, 21.56
ROWS = {"meas": "measured, 685 ID RIRs, clamped metadata", "twin": "HT twins, same RIRs", "w1_s00": "SoundSpaces (W1, RT60-matched), scattering 0",
        "w1_s03": "SoundSpaces (W1, RT60-matched), scattering 0.3", "std748": "measured, standard 748-RIR protocol (reference)"}


def reading(raw_ctrl, raw_mix, edge_ctrl, edge_mix):
    d = raw_ctrl - raw_mix
    return "HELPS" if d >= 10 and edge_mix <= edge_ctrl / 2 else "PARTIAL" if d >= 5 else "NO"


def one(a):
    from zeroshot import block
    m, r = a; S.OUT = E.OUT / m
    if r == "std748":
        from scripts.twin_adapt.eval_ckpt import load_preds
        d = load_preds(S.OUT / r / "per_entry_preds.csv"); assert d.rir_path.nunique() == 748
        return a, block(d), None, None
    d = S.load(r); e = (d.pred_angle_deg - d.gt_angle_deg).abs()
    return a, block(d), S.units(r), e.groupby([d.room, d.mic]).agg(["sum", "size"])


def curve(m):
    v = {}
    for l in open(E.RUNS / m / "log/metrics.jsonl"):
        j = json.loads(l)
        if "Valid_epoch/best_metric" in j or "Valid_epoch/error_angle_abs_deg" in j:
            v.setdefault(j["step"], {}).update(j)
    return {k: (x["Valid_epoch/error_angle_abs_deg"], x["Valid_epoch/error_radius_abs_m"]) for k, x in v.items()}


def report():
    with Pool(15) as p:
        res = p.map(one, [(m, r) for m in MODELS for r in ROWS], 1)
    B, U, X = ({a: x[i] for a, *x in res} for i in range(3))
    syn = {m: json.loads((E.OUT / m / "synth/synth.json").read_text()) for m in MODELS}
    g = {m: B[m, "meas"] for m in MODELS}; d = g["fctrl"]["raw_mae_deg"] - g["fmix"]["raw_mae_deg"]
    rd = reading(g["fctrl"]["raw_mae_deg"], g["fmix"]["raw_mae_deg"], g["fctrl"]["edge_fraction"], g["fmix"]["edge_fraction"])
    ok = syn["fmix"]["angle_mae_deg"] <= LIMIT
    a, b = X["fctrl", "meas"], X["fmix", "meas"]; assert (a.index == b.index).all() and (a["size"] == b["size"]).all()
    i = np.random.default_rng(0).integers(len(a), size=(2000, len(a))); q = (a["sum"] - b["sum"]).to_numpy(); n = a["size"].to_numpy()
    ci = np.quantile(q[i].sum(1) / n[i].sum(1), [.025, .975])
    o = [f"- **Reading, F-mix against F-ctrl on the measured 685 RIRs: {rd}.** Raw angle error {g['fmix']['raw_mae_deg']:.1f}° against {g['fctrl']['raw_mae_deg']:.1f}° ({d:+.1f}° lower; 95 % interval over microphone positions "
         f"{ci[0]:+.1f} to {ci[1]:+.1f}); edge fraction {g['fmix']['edge_fraction']:.2f} against {g['fctrl']['edge_fraction']:.2f}. Helps needs ≥ 10° and at most half the edge fraction; partial ≥ 5°.",
         f"- **Guard: {'PASSED' if ok else 'FAILED, F-mix is INVALID for the paper'}.** Synthetic angle error of F-mix {syn['fmix']['angle_mae_deg']:.2f}° (limit {LIMIT}°).", "", "## Table", "",
         "| RIRs | model | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | units correct (of 12) |", "|" + "---|" * 8]
    for r in ROWS:
        for m in MODELS:
            x = B[m, r]; u = U[m, r]
            o.append(f"| {ROWS[r] if m == 'locked' else ''} | {MODELS[m]} | {x['raw_mae_deg']:.1f} | {x['fold_mae_deg']:.1f} | {x['dist_mae_m']:.2f} | {x['edge_fraction']:.2f} | {x['within_mic_r']:+.2f} | {'–' if u is None else u} |")
    for m in MODELS:
        o.append(f"| {'synthetic test, 5 000 clips' if m == 'locked' else ''} | {MODELS[m]} | {syn[m]['angle_mae_deg']:.2f} | – | {syn[m]['distance_mae_m']:.3f} | – | – | – |")
    c = {m: curve(m) for m in ("fctrl", "fmix")}
    o += ["", "## Validation during training (locked validation list, 1 536 clips; logged only)", "", "| step | F-ctrl angle (°) / distance (m) | F-mix angle (°) / distance (m) |", "|---|---|---|"]
    o += [f"| {s} | " + " | ".join(f"{c[m][s][0]:.2f} / {c[m][s][1]:.3f}" for m in c) + " |" for s in sorted(c["fmix"])]
    (S.REPO / "reports/soundspaces/F/f1_metrics.json").write_text(json.dumps(dict(reading=rd, guard_ok=ok, diff_raw=d, diff_ci=list(ci), blocks={f"{m}|{r}": v for (m, r), v in B.items()},
                                                                  units={f"{m}|{r}": v for (m, r), v in U.items()}, synth=syn, validation=c), indent=1, default=float))
    (S.REPO / "reports/soundspaces/F/f1_tables.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__":
    report()
