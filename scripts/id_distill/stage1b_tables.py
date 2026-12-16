#!/usr/bin/env python3
"""ID-distill stage 1b: tables (reports/id-distill/stage1b/{synthetic,twins}.md), plot and the fixed reading of 1b.3.

Reading, interpretation fixed before the results were seen: "the synthetic raw error in the 0-20 and 160-180 deg bins is >= 2 x
the overall" must hold for BOTH ranges (each pooled over its clips); the range reading needs all four conditions from one variant.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
from synth_angle import OUT, errors  # noqa: E402

REP = REPO / "reports/id-distill/stage1b"
VARS = ("original", "H", "T", "HT")


def synth():
    d = pd.read_csv(OUT / "synth_per_clip.csv")
    o = ["# Synthetic test error of the locked model by angle, offset and elevation\n",
         f"Locked `best.tar`, locked corpus test split, n = {len(d)} clips (one per RIR), SNR U[5, 20] dB, held-out C2 speech and noise, seed 2024. Per-clip predictions rerun on the cached clips.",
         "Flip = raw error > 90° and folded error < 30°. It cannot occur for true angles between 60° and 120°, where the mirror image is too close. × overall = mean raw / overall mean raw.\n"]

    def tab(title, g):
        o.extend([f"## {title}\n", "| set | n | raw mean (°) | raw median (°) | folded mean (°) | folded median (°) | flip rate | distance (m) | × overall |", "|" + "---|" * 9])
        for k, v in g:
            if len(v):
                o.append(f"| {k} | {len(v)} | {v.raw.mean():.1f} | {v.raw.median():.1f} | {v.fold.mean():.1f} | {v.fold.median():.1f} | {v.flip.mean():.3f} | {v.dist_err.mean():.2f} | {v.raw.mean() / d.raw.mean():.2f} |")
        o.append("")
    end = {"0–20°": d[d.angle < 20], "160–180°": d[d.angle >= 160]}
    mid = d[(d.angle >= 20) & (d.angle < 160)]
    tab("Overall and endfire ranges", [("overall", d), *end.items(), ("both ranges", pd.concat(end.values())), ("20–160°", mid)])
    tab("True angle, 10° bins", [(f"{a}–{a + 10}°", d[(d.angle >= a) & (d.angle < a + 10)]) for a in range(0, 180, 10)])
    f = d.src_front
    tab("Source offset from the microphone's wall-parallel line (sy − my)", [("below 0 (behind; microphone nearer a side wall)", d[f < 0])] +
        [(n, d[(f >= a) & (f < b)]) for n, a, b in (("0–0.1 m", 0, .1), ("0.1–0.25 m", .1, .25), ("0.25–0.5 m", .25, .5), ("0.5–1 m", .5, 1), ("> 1 m", 1, 99))])
    tab("|Elevation|", [(f"{a}–{b}°", d[(d.elev_abs >= a) & (d.elev_abs < b)]) for a, b in ((0, 10), (10, 20), (20, 35))])
    tab("Endfire ranges by |elevation|", [(f"{k}, {n}", v[c(v)]) for k, v in end.items() for n, c in (("< 15°", lambda v: v.elev_abs < 15), ("≥ 15°", lambda v: v.elev_abs >= 15))])
    near = lambda v: v[v.dist_h.between(.5, 1.5)]  # noqa: E731
    tab("Extra: endfire ranges at 0.5–1.5 m distance (S8 is at about 0.8 m)", [(k, near(v)) for k, v in end.items()] + [("20–160°", near(mid)), ("all angles", near(d))])
    (REP / "synthetic.md").write_text("\n".join(o))
    res = {"overall": d.raw.mean(), **{k: v.raw.mean() for k, v in end.items()}, "flip_overall": d.flip.mean(), **{f"flip {k}": v.flip.mean() for k, v in end.items()}}
    plot(d)
    return res


def plot(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
    g = d.groupby((d.angle // 10).clip(0, 17) * 10 + 5)[["raw", "fold", "flip"]].mean()
    f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, n, c in (("raw", "raw", "#257de0"), ("fold", "folded", "#f47230")):
        ax[0].plot(g.index, g[k], color=c, lw=2, marker="o", ms=5, label=f"{n} error")
    ax[0].axhline(d.raw.mean(), color=ink2, lw=1, ls="--", label=f"overall raw, {d.raw.mean():.1f}°")
    ax[0].set_title("Mean angle error (deg)", loc="left", fontsize=10); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(g.index, g.flip, color="#257de0", lw=2, marker="o", ms=5)
    ax[1].set_title("Flip rate (raw > 90°, folded < 30°)", loc="left", fontsize=10)
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    for a in ax:
        a.set(xlim=(0, 180), ylim=(0, None), xlabel="true angle (deg), 10° bins"); a.set_xticks(range(0, 181, 30)); a.grid(axis="y", color=grid, lw=.6); a.tick_params(length=0)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.spines["bottom"].set_color(grid)
    f.tight_layout(); f.savefig(REP / "synthetic_by_angle.png", dpi=110)


def load(v):
    import zeroshot as z
    if v == "original":
        return z.load("dEchorate", "twin", z.selected())
    df = pd.read_csv(OUT / f"eval_{v}" / "per_entry_preds.csv")
    root = OUT / "twins" / v
    df["rel"] = [str(Path(p).relative_to(root.resolve()).parents[1]) for p in df.rir_path]
    s = z.selected(); s = s[s.dataset == "dEchorate"]
    df = df.merge(s[["rel", "room", "array", "mic", "source", "angle", "RT60"]], on="rel", suffixes=("_ev", ""))
    n = df.groupby("rel").size()
    assert len(n) == 685 and (n == 20).all() and (df.gt_angle_deg - df.angle).abs().max() < 1
    return df


def twins():
    from zeroshot import block
    P = {v: load(v) for v in VARS}
    key = ["rel", "clip_idx"] if "clip_idx" in P["H"] else None
    B = {}

    def get(v, name, sub):
        b = block(sub)
        b["flip"] = float(errors(sub, "pred_angle_deg", "gt_angle_deg")[2].mean())
        B[(v, name)] = b
    for v, a in P.items():
        get(v, "pooled", a); get(v, "pooled without S8 (extra)", a[a.source != "S8"])
        for k, g in a.groupby("array"):
            get(v, k, g)
        for k, g in a.groupby(["array", "source"]):
            get(v, " ".join(k), g)
        for k, g in a.groupby("room"):
            get(v, k, g)
    o = ["# Re-simulated dEchorate ID twins, locked model\n",
         "Locked `best.tar`, 685 ID RIRs, 20 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`; same clips for all variants. "
         "Original = stored twins (stage 1 predictions). H: height 2.5 m. T: RT60 = max(RT60, 0.2 s). HT: both. Errors and flip rate are clip-level; r and order accuracy use per-RIR medians.\n"]
    M = (("raw (°)", "raw_mae_deg", ".1f"), ("folded (°)", "fold_mae_deg", ".1f"), ("distance (m)", "dist_mae_m", ".2f"), ("flip rate", "flip", ".2f"),
         ("within-mic r", "within_mic_r", "+.2f"), ("order acc.", "pair_order_acc", ".2f"))
    for name in ("pooled", "pooled without S8 (extra)", "A0", "A1"):
        o += [f"## {name}\n", "| variant | " + " | ".join(m[0] for m in M) + " |", "|" + "---|" * 7]
        o += [f"| {v} | " + " | ".join(format(B[(v, name)][k], s) for _, k, s in M) + " |" for v in VARS] + [""]
    names = [f"{a} {s}" for a in ("A0", "A1") for s in ("S0", "S1", "S2", "S3", "S6", "S7", "S8")]
    rooms = sorted(P["H"].room.unique())
    rt = P["H"].groupby("room").RT60.first()
    for title, ns in (("Per array and source", names), ("Per configuration (stored RT60)", rooms)):
        for lab, k, s in M[:4]:
            o += [f"## {title}: {lab}\n", "| set | " + " | ".join(VARS) + " |", "|" + "---|" * 5]
            o += [f"| {n}{f' ({rt[n]:.2f} s)' if n in rt.index else ''} | " + " | ".join(format(B[(v, n)][k], s) for v in VARS) + " |" for n in ns] + [""]
    (REP / "twins.md").write_text("\n".join(o))
    (OUT / "twins_metrics.json").write_text(json.dumps({" | ".join(k): v for k, v in B.items()}, indent=1, default=float))
    # determinism: configurations with RT60 >= 0.2 s are unchanged by T
    hi = P["T"][P["T"].RT60 >= .2].merge(P["original"], on=["rel", "gt_angle_deg"] + (key[1:] if key else []), suffixes=("", "_o")) if key else None
    if hi is not None:
        print("T = original where RT60 >= 0.2 s: share of equal predictions", (hi.pred_angle_deg == hi.pred_angle_deg_o).mean(), len(hi))
    return B


if __name__ == "__main__":
    REP.mkdir(parents=True, exist_ok=True)
    s = synth()
    print(json.dumps(s, indent=1)); print((REP / "synthetic.md").read_text())
    if len(sys.argv) > 1 and sys.argv[1] == "synth":
        sys.exit()
    B = twins()
    print((REP / "twins.md").read_text())
    ok = {v: all((B[(v, a)]["raw_mae_deg"] <= 25) and (B[(v, f"{a} S8")]["raw_mae_deg"] <= 45) for a in ("A0", "A1")) for v in VARS[1:]}
    endf = all(s[k] >= 2 * s["overall"] for k in ("0–20°", "160–180°"))
    reading = "RANGE EXPLAINS THE FLIPS" if any(ok.values()) else ("ENDFIRE WEAKNESS" if endf else "NEITHER")
    print("variants meeting the range criterion:", ok, "| endfire >= 2x in both ranges:", endf, "| READING:", reading)
