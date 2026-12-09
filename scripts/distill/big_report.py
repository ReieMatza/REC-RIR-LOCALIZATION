#!/usr/bin/env python3
"""D-big / L-big report (reports/distill-big/EXPERIMENTS_DISTILL_BIG.md, sections 6 and 7) -> reports/distill-big/report.md.

Inputs: /storage/reie/experiments/distill-big/{step0,D,L}/... (results.json per checkpoint; metrics.jsonl), the
pre-flight (reports/distill-big/preflight/preflight.json) and, for the comparison with the pilot, the pilot's
step-20 000 prediction CSVs (D and L), re-scored per test set with the same metrics (big_metrics.set_metrics).
Verdicts at step 7 500, criteria fixed in advance (section 6).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT  # noqa: E402
from big_eval import summary  # noqa: E402
from big_metrics import TEST_SETS, set_metrics  # noqa: E402
from scripts.twin_adapt.eval_ckpt import load_preds  # noqa: E402

EXP = Path("/storage/reie/experiments/distill-big")
PILOT = Path("/storage/reie/experiments/distill")
OUT = PROJECT / "reports/distill-big"
STEPS = [0, 2500, 5000, 7500]
LAST = 7500
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
TESTS = ("T3", "T1", "T2")


def res(arm, step):
    p = EXP / "step0/results.json" if step == 0 else EXP / arm / "evals" / f"step{step}" / "results.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if "synth_1000" in r and "gap" in r else None


def f(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{d}f}"


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)


def verdict(arm, t, r, r0, rL, pf):
    """Section 6 criteria for test t at step 7500."""
    n = r["meas_normal"][t]
    thr = pf["teacher_ceilings_on_twin"][f"{t}_thresholds"]
    c = {}
    c[1] = (n["pair_order_acc"] >= thr["pair_order_acc"] and n["within_mic_r"] >= thr["within_mic_r"],
            f"order acc {n['pair_order_acc']:.2f} (≥ {thr['pair_order_acc']:.2f}), within-mic r {n['within_mic_r']:+.2f} (≥ {thr['within_mic_r']:.2f})")
    if t == "T1":
        ref, refname = n["trainsrc_const_raw"], "training-source constant"
    else:
        ref, refname = n["global_const_raw"], "global constant"
    c[2] = (n["raw_mae_deg"] < ref and n["edge_fraction"] <= 0.25,
            f"raw {n['raw_mae_deg']:.1f}° (< {refname} {ref:.1f}°), edge {n['edge_fraction']:.2f} (≤ 0.25)")
    sw = r["meas_arrayswap"][t]["raw_mae_deg"]
    c[3] = (sw - n["raw_mae_deg"] >= 10, f"arrays swapped {sw:.1f}° − {n['raw_mae_deg']:.1f}° = {sw - n['raw_mae_deg']:+.1f}° (≥ 10°)")
    g, g0 = r["synth_1000"]["angle_mae_deg"], r0["synth_1000"]["angle_mae_deg"]
    c[4] = (g <= g0 + 2, f"synthetic guard {g:.2f}° vs locked {g0:.2f}° (≤ +2°)")
    if arm == "D" and rL is not None:
        lr = rL["meas_normal"][t]["within_mic_r"]
        c[5] = (n["within_mic_r"] - lr >= 0.2, f"within-mic r {n['within_mic_r']:+.2f} vs L-big {lr:+.2f} (≥ +0.2)")
    ok = all(v[0] for v in c.values())
    v = "PASS" if ok else ("PARTIAL" if (c[1][0] or c[2][0]) else "FAIL")
    return v, c


def pilot_by_test():
    """Pilot D and L at step 20 000, re-scored per test set from their prediction CSVs (no references)."""
    out = {}
    for a in ("D", "L"):
        ev = PILOT / a / "evals" / "step20000"
        ho = load_preds(ev / "meas_S3S7_normal" / "per_entry_preds.csv")
        tr = load_preds(ev / "meas_train_normal" / "per_entry_preds.csv")
        hs = load_preds(ev / "meas_S3S7_arrayswap" / "per_entry_preds.csv")
        out[a] = {}
        for t in TESTS:
            src = tr if t == "T2" else ho
            out[a][t] = set_metrics(src, t, refs=False)
            out[a][t]["arrayswap_raw"] = set_metrics(hs, t, refs=False).get("raw_mae_deg") if t != "T2" else None
    return out


def loss_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logs = {a: pd.read_json(EXP / a / "log/metrics.jsonl", lines=True) for a in ("D", "L")}

    def style(ax, title):
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=7)

    def smooth(y):
        return pd.Series(y).rolling(10, min_periods=1, center=True).mean()

    files = []
    syn = ["syn_cln", "syn_rvb", "syn_rec", "syn_angle", "syn_radius", "syn_total"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.5), dpi=150)
    for ax, t in zip(axs.flat, syn):
        for a, col in (("D", BLUE), ("L", ORANGE)):
            y = smooth(logs[a][t])
            ax.plot(logs[a].step, y, color=col, linewidth=1.5, label=f"{a}-big")
            ax.text(logs[a].step.iloc[-1], y.iloc[-1], f" {a}", color=INK, fontsize=7, va="center")
        style(ax, t)
    axs.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Synthetic replay losses, D-big and L-big (50-step means, 10-point rolling mean)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.supxlabel("optimizer step", fontsize=8, color=INK2)
    fig.tight_layout()
    p = OUT / "loss_synthetic.png"
    fig.savefig(p)
    plt.close(fig)
    files.append(p.name)
    # real terms per group: one panel per term, one line per group (G1, G2, G3), fixed group colours
    gcol = {"G1": BLUE, "G2": ORANGE, "G3": "#2a9d6f"}
    for a, terms in (("D", ["real_kl_angle", "real_kl_radius", "real_emb", "real_trunk", "real_total"]),
                     ("L", ["real_angle", "real_radius", "real_total"])):
        fig, axs = plt.subplots(1, len(terms), figsize=(2.4 * len(terms) + 1, 3.0), dpi=150)
        for ax, t in zip(np.atleast_1d(axs), terms):
            for g, col in gcol.items():
                k = f"{g}_{t}"
                if k in logs[a] and logs[a][k].notna().any():
                    y = smooth(logs[a][k].interpolate(limit_direction="both"))
                    ax.plot(logs[a].step, y, color=col, linewidth=1.5, label=g)
                    ax.text(logs[a].step.iloc[-1], y.iloc[-1], f" {g}", color=INK, fontsize=7, va="center")
            style(ax, t)
        np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{a}-big: losses on the real pairs per group (G1 arr01 A1; G2 arrays 2–5; G3 BUT)", fontsize=10, color=INK, x=0.01, ha="left")
        fig.supxlabel("optimizer step", fontsize=8, color=INK2)
        fig.tight_layout()
        p = OUT / f"loss_real_{a}.png"
        fig.savefig(p)
        plt.close(fig)
        files.append(p.name)
    return files


def main():
    pf = json.loads((OUT / "preflight/preflight.json").read_text())
    r0, rD, rL = res("", 0), res("D", LAST), res("L", LAST)
    commit = subprocess.run(["git", "-C", str(PROJECT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# D-big / L-big: report", "",
         "Written by the worker. Plan: `reports/distill-big/EXPERIMENTS_DISTILL_BIG.md`. Verdicts at step 7 500 with the "
         "criteria fixed in section 6; T3 (A0 × held-out S3, S7) is the main test, T1 (A1 × S3, S7) and T2 (A0 × training "
         "sources S0, S1, S2, S6) are secondary. S8 is in no test set.", ""]
    for arm, r in (("D", rD), ("L", rL)):
        if r is None:
            L += [f"**{arm}-big: step {LAST} not evaluated yet.**", ""]
            continue
        for t in TESTS:
            v, c = verdict(arm, t, r, r0, rL if arm == "D" else None, pf)
            tag = "main" if t == "T3" else "secondary"
            L.append(f"**{arm}-big, {t} ({tag}): {v}.** " + "; ".join(f"{k}. {'met' if ok else 'not met'}: {txt}" for k, (ok, txt) in c.items()))
            L.append("")
    # comparison
    pil = pilot_by_test()
    L += ["## Comparison at the judged step", "",
          "D-big and L-big at step 7 500; the pilot's D and L at step 20 000, re-scored per test set from their prediction CSVs "
          "(the pilot trained on A0 and A1 × S0, S1, S2, S6, so T2 was a training set for the pilot, not a test). Locked = step 0; "
          "teacher = locked model on the twin (pre-flight ceiling).", ""]
    for t in TESTS:
        rows = []
        for name, x in (("locked (step 0)", r0["meas_normal"][t] if r0 else None),
                        ("teacher on twin (ceiling)", pf["teacher_ceilings_on_twin"][t]),
                        ("D-big 7 500", rD["meas_normal"][t] if rD else None), ("L-big 7 500", rL["meas_normal"][t] if rL else None),
                        ("pilot D 20 000", pil["D"][t]), ("pilot L 20 000", pil["L"][t])):
            if x is None:
                continue
            sw = {"locked (step 0)": r0 and r0["meas_arrayswap"][t]["raw_mae_deg"], "D-big 7 500": rD and rD["meas_arrayswap"][t]["raw_mae_deg"],
                  "L-big 7 500": rL and rL["meas_arrayswap"][t]["raw_mae_deg"], "pilot D 20 000": pil["D"][t].get("arrayswap_raw"),
                  "pilot L 20 000": pil["L"][t].get("arrayswap_raw")}.get(name)
            rows.append([name, f(x["raw_mae_deg"]), f(x["fold_mae_deg"]), f(x["dist_mae_m"], 2), f(x["edge_fraction"], 2),
                         f(x["pair_order_acc"], 2), f(x["within_mic_r"], 2), f(sw)])
        n0 = r0["meas_normal"][t]
        thr = pf["teacher_ceilings_on_twin"][f"{t}_thresholds"]
        L += [f"**{t}** ({TEST_SETS[t][0]} × {', '.join(TEST_SETS[t][1])}; {n0['n_rirs']} RIRs). Thresholds: order ≥ {thr['pair_order_acc']:.2f}, "
              f"r ≥ {thr['within_mic_r']:.2f}. References: global constant {n0['global_const_raw']:.1f}° raw"
              + (f", training-source constant {n0['trainsrc_const_raw']:.1f}°" if t == "T1" else "")
              + f", oracle constant per position {n0['oracle_const_raw']:.1f}° (oracle, not a gate).", "",
              table(["model", "raw °", "folded °", "dist m", "edge", "order acc", "within-mic r", "raw arrays swapped °"], rows)]
    # per arm over checkpoints
    for arm in ("D", "L"):
        L += [f"## {arm}-big over checkpoints", ""]
        for t in TESTS:
            rows = []
            for st in STEPS:
                r = res(arm, st)
                if r is None:
                    continue
                s = summary(r)[t]
                rows.append([st, f(s["raw"]), f(s["raw_rir_median"]), f(s["fold"]), f(s["dist"], 2), f(s["edge"], 2),
                             f(s["r_angle"], 2), f(s["r_dist"], 2), f(s["pair_order_acc"], 2), f(s["within_mic_r"], 2),
                             f(s["within_mic_r_clip"], 2), f(s["arrayswap_raw"]), f(s["twin_raw"]), f(s["twin_pair_order_acc"], 2),
                             f(s["gap_kl"], 2), f(s["gap_emb"], 2), f(s["gap_trunk"], 3)])
            L += [f"**{t}**", "", table(["step", "raw", "raw RIR-med", "folded", "dist m", "edge", "r(angle)", "r(dist)", "order acc",
                                         "within-mic r", "within-mic r clip (not a gate)", "raw arrays swapped", "student on twin raw",
                                         "student on twin order", "gap KL", "gap emb", "gap trunk"], rows)]
        rows = []
        for st in STEPS:
            r = res(arm, st)
            if r is None:
                continue
            s = summary(r)
            rows.append([st, f(s["G1_memo_raw"]), f(s["G2_memo_raw"]), f(s["G3_memo_raw"]), f(s["synth_1000"], 2), f(s["synth_5000"], 2)])
        L += ["Memorisation (measured training pairs, raw °) and synthetic guard:", "",
              table(["step", "G1 (arr01 A1)", "G2 (arrays 2–5)", "G3 (BUT)", "synth 1000 °", "synth 5000 °"], rows)]
    # per source
    L += ["## Per source at step 7 500 (raw ° / edge)", ""]
    for t in TESTS:
        srcs = TEST_SETS[t][1]
        rows = []
        for name, r in (("locked (step 0)", r0), ("D-big", rD), ("L-big", rL)):
            if r is None:
                continue
            bs = r["meas_normal"][t]["by_source"]
            rows.append([name] + [f"{f(bs[s_]['raw_mae_deg'])} / {f(bs[s_]['edge_fraction'], 2)}" if s_ in bs else "–" for s_ in srcs])
        L += [f"**{t}**", "", table(["model", *srcs], rows)]
    # pre-flight
    tc = pf["teacher_ceilings_on_twin"]
    L += ["## Pre-flight (details: PREFLIGHT.md)", "",
          table(["test", "teacher order acc", "teacher within-mic r", "threshold order", "threshold r"],
                [[t, f(tc[t]["pair_order_acc"], 3), f(tc[t]["within_mic_r"], 2), f(tc[f"{t}_thresholds"]["pair_order_acc"], 2),
                  f(tc[f"{t}_thresholds"]["within_mic_r"], 2)] for t in TESTS]),
          f"Training pairs after filters: G1 {pf['counts']['final_train_pairs']['G1']}, G2 {pf['counts']['final_train_pairs']['G2']}, "
          f"G3 {pf['counts']['final_train_pairs']['G3']} (G1 teacher-error filter dropped {pf['counts']['teacher_filter_G1']['dropped_total']}, "
          f"{pf['counts']['teacher_filter_G1']['dropped_by_source'].get('S2', 0)} of them S2). σ_d median {pf['sigma']['sigma_d_median']:.3f}, "
          f"σ_c median {pf['sigma']['sigma_c_median']:.3f}.", ""]
    files = loss_plots()
    L += ["## Loss curves (every term)", ""] + [f"![{p}]({p})" for p in files] + [""]
    L += ["## Commands and code", "",
          f"- Code: branch `twin-adapt`; report generated at `{commit}` by `scripts/distill/big_report.py`.",
          "- Data: `python scripts/distill/big_data.py candidates`, `... big_data.py filter`; pre-flight `scripts/distill/big_preflight.py`.",
          "- Launch: `bash scripts/distill/run_big.sh` (D-big GPU 0, L-big GPU 1, one `big_eval.py watch` per arm). Training: "
          "`train_distill.py --arm D|L --pairs /storage/reie/experiments/distill-big/pairs_train.csv --balance group --steps 7500 "
          "--ckpt-every 2500 [--kl-groups G1 --sigma /storage/reie/experiments/distill-big/sigma.pt]`.",
          "- Step 0: `python scripts/distill/big_eval.py one --arm L --ckpt <locked best.tar> --out /storage/reie/experiments/distill-big/step0 --full`.",
          "- Per-RIR prediction CSVs: `/storage/reie/experiments/distill-big/{step0,D,L}/…/per_entry_preds.csv`.",
          "- W&B: project `rec-rir-localization`, group `distill-big`, runs `distill-big-D`, `distill-big-L` (mirrored by "
          "`scripts/distill/wandb_sync.py`).", ""]
    (OUT / "report.md").write_text("\n".join(L))
    print("wrote", OUT / "report.md")


if __name__ == "__main__":
    main()
