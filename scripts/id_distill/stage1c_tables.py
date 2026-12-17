#!/usr/bin/env python3
"""ID-distill stage 1c tables, plots and fixed readings -> reports/id-distill/stage1c/{shift.md,shift_positions.csv,clamped.md,shift_*.png}."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
import zeroshot as z  # noqa: E402
from shift_test import CELLS, OUT  # noqa: E402
from synth_angle import errors  # noqa: E402

REP, BAD = REPO / "reports/id-distill/stage1c", 60.0


def shift():
    d = pd.read_csv(OUT / "eval_shift/per_entry_preds.csv")
    root = (OUT / "shift_tree").resolve()
    k = [Path(p).relative_to(root).parts for p in d.rir_path]
    d["cell"], d["pos"], d["room9"] = [x[0] for x in k], [x[1] for x in k], [x[2] for x in k]
    d["raw"], d["fold"], d["flip"] = errors(d, "pred_angle_deg", "gt_angle_deg")
    n = d.groupby(["cell", "pos"]).size(); assert (n == 90).all(), n.value_counts()
    p = pd.read_csv(OUT / "positions.csv", keep_default_na=False)
    g = d.groupby(["cell", "pos"]).agg(gt=("gt_angle_deg", "first"), raw_median=("raw", "median"), raw_mean=("raw", "mean"), fold_median=("fold", "median"), flip_rate=("flip", "mean"),
                                      pred_median=("pred_angle_deg", "median"), dist_mae=("pred_radius_m", lambda x: float((x - d.loc[x.index, "gt_radius_m"]).abs().mean()))).reset_index()
    p = p.merge(g, on=["cell", "pos"], how="left", validate="one_to_one")
    assert p[p.kept == 1].raw_median.notna().all() and ((p.angle - p["gt"]).abs().dropna() < 1).all()
    p["bad"] = np.where(p.kept == 1, p.raw_median > BAD, np.nan)
    REP.mkdir(parents=True, exist_ok=True); p.to_csv(REP / "shift_positions.csv", index=False, float_format="%.3f")
    o, R = ["# Position-shift test, per position\n", "Locked `best.tar`; simulated rooms; 90 clips per position (9 rooms × 10 clips), SNR 20 dB, seed 42. Bad = median raw error > 60°.\n"], {}
    for c, (mic, src, kind) in CELLS.items():
        v = p[p.cell == c]; k = v[v.kept == 1]; u = k[k.moved == "none"].iloc[0]; far = k[k.d >= .25]; share = float(far.bad.mean())
        rd = "control" if kind == "control" else "NOT REPRODUCED" if not u.bad else "ISOLATED POSITION" if share <= .25 else "REGION" if share >= .75 else "MIXED"
        R[c] = dict(reading=rd, mic=mic, unshifted_raw=float(u.raw_median), unshifted_bad=bool(u.bad), n_far=len(far), bad_far=int(far.bad.sum()), share_far=share, n_shift=len(k) - 1, bad_all=int(k[k.d > 0].bad.sum()), dropped=int((v.kept == 0).sum()),
                    **{f"bad_far_{w}": f"{int(far[far.moved == w].bad.sum())}/{int((far.moved == w).sum())}" for w in ("source", "mic")})
        o += [f"## {c} ({mic}, {kind}): {rd}\n", "| moved | shift | true angle (°) | distance (m) | median prediction (°) | median raw (°) | median folded (°) | flip rate | bad |", "|" + "---|" * 9]
        for r in v.itertuples():
            o.append(f"| {r.moved} | {r.axis} {r.d:.2f} m | {r.angle:.1f} | {r.dist:.2f} | " + (f"{r.pred_median:.0f} | {r.raw_median:.1f} | {r.fold_median:.1f} | {r.flip_rate:.2f} | {'**yes**' if r.bad else 'no'} |" if r.kept else f"dropped ({r.fails}) | – | – | – | – |"))
        o.append("")
        rt = d[(d.cell == c) & (d.pos == "p00_none")].assign(rt=lambda x: x.room9.str.split("_").str[0]).groupby("room9").raw.median()
        o += ["Unshifted, median raw error per room: " + ", ".join(f"{a} {b:.0f}°" for a, b in rt.items()) + ".\n"]
    (REP / "shift.md").write_text("\n".join(o)); (OUT / "readings.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
    plots(p)


def plots(p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
    for c, (mic, src, kind) in CELLS.items():
        f, ax = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
        v = p[(p.cell == c) & (p.kept == 1)]; u = v[v.moved == "none"]
        for a, who in zip(ax, ("source", "mic")):
            for t, col, mk in (("x", "#257de0", "o"), ("y", "#f47230", "s")):
                w = v[(v.moved == who) & v.axis.str.endswith(t)]
                xs = np.r_[w.d * np.where(w.axis.str.startswith("+"), 1, -1), 0]; ys = np.r_[w.raw_median, u.raw_median]; i = np.argsort(xs)
                a.plot(xs[i], ys[i], color=col, lw=2, marker=mk, ms=6, label=f"along {t}")
            a.axhline(BAD, color=ink2, lw=1, ls="--"); a.text(.6, BAD + 2, "bad above 60°", ha="right", fontsize=8, color=ink2)
            a.set_title(f"{'Source' if who == 'source' else 'Microphone'} moved", loc="left", fontsize=10)
            a.set(xlim=(-.6, .6), ylim=(0, 180), xlabel="shift (m)"); a.set_yticks(range(0, 181, 30)); a.grid(axis="y", color=grid, lw=.6); a.tick_params(length=0)
            for s in ("top", "right", "left"):
                a.spines[s].set_visible(False)
            a.spines["bottom"].set_color(grid)
        ax[0].set_ylabel("median raw error (°)"); ax[0].legend(frameon=False, fontsize=8, loc="upper left")
        f.suptitle(f"{mic} × {src} ({kind} cell): error against position shift", x=.01, ha="left", fontsize=10)
        f.tight_layout(); f.savefig(REP / f"shift_{c}.png", dpi=110); plt.close(f)


def load_clamped():
    """Same RIR files (symlinked) and order as stage 1's measured run: the same per-clip keys."""
    s = z.selected(); s = s[s.dataset == "dEchorate"]; t = OUT / "meas_clamped"
    key = {str(w): r for r in s.rel for w in (t / r / "RIR").resolve().glob("*.wav")}
    d = pd.read_csv(OUT / "eval_meas_clamped/per_entry_preds.csv"); d["rel"] = d.rir_path.map(key)
    d = d.merge(s[["rel", "room", "array", "mic", "source", "angle", "RT60"]], on="rel", suffixes=("_ev", ""))
    n = d.groupby("rel").size(); assert len(n) == 685 and (n == 20).all() and (d.gt_angle_deg - d.angle).abs().max() <= 1
    return d


def clamped():
    P = {"original": z.load("dEchorate", "meas", z.selected()), "clamped": load_clamped()}
    M = (("raw_mae_deg", ".1f"), ("fold_mae_deg", ".1f"), ("dist_mae_m", ".2f"), ("edge_fraction", ".2f"), ("within_mic_r", "+.2f"), ("pair_order_acc", ".2f"))
    f = lambda x, s: "–" if pd.isna(x) else format(x, s)  # noqa: E731
    g = lambda d: {"Overall and per array": {"all ID": d, "A0": d[d.array == "A0"], "A1": d[d.array == "A1"], "without S8 (extra)": d[d.source != "S8"]},  # noqa: E731
                   "Per array and source": {" ".join(k): v for k, v in d.groupby(["array", "source"])},
                   "Per configuration": {f"{k} (RT60 {v.RT60.iloc[0]:.2f} s)": v for k, v in d.groupby("room")}}
    A, B = g(P["original"]), g(P["clamped"])
    o, J = ["# Locked model on the 685 measured dEchorate ID RIRs: clamped against original metadata\n",
         "Locked `best.tar`; 20 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`; same clips. Each cell: **original (stage 1) / clamped** "
         "(height ≥ 2.5 m, RT60 ≥ 0.2 s). Raw, folded and distance errors are clip-level; the rest use per-RIR medians.\n"], {}
    for t in A:
        o += [f"## {t}\n", "| set | RIRs | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | order acc. |", "|" + "---|" * 8]
        for k in A[t]:
            b = [z.block(x[t][k]) for x in (A, B)]; J[k] = {"original": b[0], "clamped": b[1]}
            o.append(f"| {k} | {b[0]['n_rirs']} | " + " | ".join(" / ".join(f(q[m], s) for q in b) for m, s in M) + " |")
        o.append("")
    (REP / "clamped.md").write_text("\n".join(o)); (OUT / "clamped_metrics.json").write_text(json.dumps(J, indent=1, default=float)); print("\n".join(o))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"shift": shift, "clamped": clamped}[c]()
