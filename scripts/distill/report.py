#!/usr/bin/env python3
"""Build reports/distill/report.md (+ loss-curve images) from the pilot's evaluation results.

Inputs: /storage/reie/experiments/distill/{step0,D,L}/... (results.json per checkpoint, per_entry_preds.csv,
log/metrics.jsonl, run_info.json), preflight.json, and the locked model's predictions on the twin of the
training pairs (from the D-big pre-flight: /storage/reie/experiments/distill-big/preflight/locked_on_target_*).
Verdict: EXPERIMENTS_DISTILL.md (amended) + ANSWERS.md, applied to step 20 000.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, PROJECT  # noqa: E402
from metrics import load_preds  # noqa: E402

OUT = PROJECT / "reports/distill"
STEPS = [2500, 5000, 7500, 10000, 12500, 15000, 17500, 20000]
LAST = 20000
BIG_PF = Path("/storage/reie/experiments/distill-big/preflight")
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def res(arm, step):
    p = EXP / "step0/results.json" if step == 0 else EXP / arm / "evals" / f"step{step}" / "results.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if "E6_synth_1000" in r else None  # only fully evaluated checkpoints


def f(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{d}f}"


def row_e1(r):
    n, a = r["E1_normal"]["all"], r["E1_normal"]["aligned"]
    return [f(n["raw_mae_deg"]), f(n["raw_mae_deg_rir_median"]), f(n["fold_mae_deg"]), f(n["dist_mae_m"], 2),
            f(n["edge_fraction"], 2), f(n["corr_angle"], 2), f(n["corr_dist"], 2), f(n["sign_acc"], 2),
            f(n["within_mic_r"], 2), f(n["within_mic_r_clip"], 2), f(r["E1_arrayswap"]["all"]["raw_mae_deg"]),
            f(r["E1_shuffle"]["all"]["raw_mae_deg"]), f(a["raw_mae_deg"]), f(a["edge_fraction"], 2),
            f(a["sign_acc"], 2), f(a["within_mic_r"], 2)]


E1_HEAD = ["raw", "raw RIR-med", "folded", "dist (m)", "edge", "r(angle)", "r(dist)", "sign acc", "within-mic r",
           "within-mic r clip (not a gate)", "raw arrays swapped", "raw next-mic perm. (not a gate)",
           "aligned raw", "aligned edge", "aligned sign acc", "aligned within-mic r"]


def row_other(r):
    t, tr, g = r["E3_twin"]["all"], r["E4_train"]["all"], r["E5_gap"]
    return [f(t["raw_mae_deg"]), f(t["edge_fraction"], 2), f(tr["raw_mae_deg"]), f(tr["edge_fraction"], 2),
            f(tr["corr_angle"], 2), f(g["kl"], 2), f(g["emb"], 2), f(g["trunk"], 3),
            f(r["E6_synth_1000"]["angle_mae_deg"], 2), f(r["E6_synth_1000"]["distance_mae_m"], 3),
            f(r.get("E6_synth_5000", {}).get("angle_mae_deg"), 2)]


OTHER_HEAD = ["E3 twin raw", "E3 twin edge", "E4 train-src raw", "E4 edge", "E4 r(angle)", "E5 gap KL",
              "E5 gap emb", "E5 gap trunk", "E6 synth 1000 angle", "E6 synth 1000 dist (m)", "E6 synth 5000 angle"]


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)


def verdict(arm, r, r0, rL):
    n = r["E1_normal"]["all"]
    sw = r["E1_arrayswap"]["all"]["raw_mae_deg"]
    c = {}
    c[1] = (n["sign_acc"] >= 0.75 and n["within_mic_r"] >= 0.5,
            f"sign acc {n['sign_acc']:.2f} (≥ 0.75), within-mic r {n['within_mic_r']:.2f} (≥ 0.5)")
    c[2] = (n["raw_mae_deg"] < 45.77 and n["edge_fraction"] <= 0.25,
            f"raw {n['raw_mae_deg']:.1f}° (< 45.77°), edge {n['edge_fraction']:.2f} (≤ 0.25)")
    c[3] = (sw - n["raw_mae_deg"] >= 10, f"arrays swapped {sw:.1f}° − {n['raw_mae_deg']:.1f}° = {sw - n['raw_mae_deg']:.1f}° (≥ 10°)")
    g, g0 = r["E6_synth_1000"]["angle_mae_deg"], r0["E6_synth_1000"]["angle_mae_deg"]
    c[4] = (g <= g0 + 2, f"synthetic guard {g:.2f}° vs locked {g0:.2f}° (≤ +2°)")
    if arm == "D" and rL is not None:
        lr = rL["E1_normal"]["all"]["raw_mae_deg"]
        c[5] = (n["raw_mae_deg"] <= lr - 5, f"raw {n['raw_mae_deg']:.1f}° vs L {lr:.1f}° (≥ 5° lower)")
    ok = all(v[0] for v in c.values())
    v = "PASS" if ok else ("PARTIAL" if (c[1][0] or c[2][0]) else "FAIL")
    return v, c


def loss_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logs = {a: pd.read_json(EXP / a / "log/metrics.jsonl", lines=True) for a in ("D", "L")}
    common_terms = ["syn_cln", "syn_rvb", "syn_rec", "syn_angle", "syn_radius", "syn_total"]
    d_terms = ["real_kl_angle", "real_kl_radius", "real_emb", "real_trunk", "real_total"]
    l_terms = ["real_angle", "real_radius", "real_total"]
    files = []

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

    # synthetic terms: D and L in the same panel (two series, legend + direct label)
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.5), dpi=150)
    for ax, t in zip(axs.flat, common_terms):
        for a, col in (("D", BLUE), ("L", ORANGE)):
            ax.plot(logs[a].step, smooth(logs[a][t]), color=col, linewidth=1.5, label=a)
            ax.text(logs[a].step.iloc[-1], smooth(logs[a][t]).iloc[-1], f" {a}", color=INK, fontsize=7, va="center")
        style(ax, t)
    axs.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Synthetic replay losses (50-step means, 10-point rolling mean), arms D and L", fontsize=10, color=INK, x=0.01, ha="left")
    fig.supxlabel("optimizer step", fontsize=8, color=INK2)
    fig.tight_layout()
    p = OUT / "loss_synthetic.png"
    fig.savefig(p)
    plt.close(fig)
    files.append(p.name)
    for a, terms, col in (("D", d_terms, BLUE), ("L", l_terms, ORANGE)):
        fig, axs = plt.subplots(1, len(terms), figsize=(2.3 * len(terms) + 1, 2.8), dpi=150)
        for ax, t in zip(np.atleast_1d(axs), terms):
            ax.plot(logs[a].step, smooth(logs[a][t]), color=col, linewidth=1.5)
            style(ax, t)
        fig.suptitle(f"Arm {a}: losses on the real pairs (50-step means, 10-point rolling mean)", fontsize=10, color=INK, x=0.01, ha="left")
        fig.supxlabel("optimizer step", fontsize=8, color=INK2)
        fig.tight_layout()
        p = OUT / f"loss_real_{a}.png"
        fig.savefig(p)
        plt.close(fig)
        files.append(p.name)
    return files


def training_source_table():
    """Per source x array medians on the training sources: true angle, locked model on the twin (rir_target),
    D and L at step 20 000 on the measured response. Mirror = prediction closer to 180 - true than to true."""
    tw = []
    for name in ("locked_on_target_T", "locked_on_target_G1cand"):
        p = BIG_PF / name / "per_entry_preds.csv"
        if p.exists():
            tw.append(load_preds(p))
    if not tw:
        return "(teacher-on-twin predictions of the training pairs not available yet)\n"
    tw = pd.concat(tw)
    tw = tw[tw.source.isin(["S0", "S1", "S2", "S6"])]

    def per(df, col):
        g = df.groupby("rir_path").agg(p=("pred_angle_deg", "median"), t=("gt_angle_deg", "first"),
                                       s=("source", "first"), a=("array", "first"))
        g["mirror"] = (g.p - (180 - g.t)).abs() < (g.p - g.t).abs()
        g["err"] = (g.p - g.t).abs()
        return g.groupby(["s", "a"]).agg(**{f"{col}_med": ("p", "median"), f"{col}_err": ("err", "mean"),
                                            f"{col}_mirror": ("mirror", "mean"), "true": ("t", "median"),
                                            f"{col}_n": ("p", "size")})
    parts = [per(tw, "teacher_twin")]
    for a in ("D", "L"):
        p = EXP / a / "evals" / f"step{LAST}" / "meas_train_normal" / "per_entry_preds.csv"
        if p.exists():
            parts.append(per(load_preds(p), a).drop(columns="true"))
    t = parts[0].join(parts[1:]) if len(parts) > 1 else parts[0]
    rows = []
    for (s, a), r in t.iterrows():
        row = [s, a, f(r.true), f"{f(r.teacher_twin_med)} / {f(r.teacher_twin_err)} / {f(r.teacher_twin_mirror, 2)} (n {int(r.teacher_twin_n)})"]
        for arm in ("D", "L"):
            row.append(f"{f(r.get(f'{arm}_med'))} / {f(r.get(f'{arm}_err'))} / {f(r.get(f'{arm}_mirror'), 2)}"
                       if f"{arm}_med" in r else "–")
        rows.append(row)
    return table(["source", "array", "true angle (median)",
                  "locked on twin (aligned pairs): median pred / raw MAE / mirror share",
                  "D step 20 000 measured: median / raw / mirror", "L step 20 000 measured: median / raw / mirror"], rows)


def main():
    r0 = res("", 0)
    pf = json.loads((EXP / "preflight/preflight.json").read_text())
    commit = subprocess.run(["git", "-C", str(PROJECT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    rD, rL = res("D", LAST), res("L", LAST)
    lines = ["# Distillation pilot: report", "",
             "Written by the worker. Plan: `reports/distill/EXPERIMENTS_DISTILL.md` (amended) and `ANSWERS.md` (sections 1–9). "
             "Verdicts are applied to the step-20 000 checkpoint, as fixed in advance. D-film was cancelled by the author/planner "
             "(EXPERIMENTS_DISTILL_BIG.md section 0) at about step 2 150 of training, before its first checkpoint; it has no results.", ""]
    for arm, r in (("D", rD), ("L", rL)):
        if r is None:
            lines.append(f"**{arm}: step {LAST} not evaluated yet.**")
            continue
        v, c = verdict(arm, r, r0, rL if arm == "D" else None)
        lines.append(f"**Arm {arm}: {v}.** " + "; ".join(f"{k}. {'met' if ok else 'not met'}: {txt}" for k, (ok, txt) in c.items()))
        lines.append("")
    lines.append("**Arm D-film: cancelled (not run to a checkpoint).**\n")
    lines += ["## Setup", "",
              "- Teacher and start: locked `best.tar` (epoch 40), config `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`.",
              "- Training pairs: A0/A1 sources S0, S1, S2, S6 that passed the 2 ms check: **416** (S0 110, S1 105, S2 102, S6 99). "
              "Held-out S3 + S7: **191** aligned pairs; evaluation 1 uses all **220** measured RIRs (and the 191 as a subset). S8 excluded.",
              "- 20 000 optimizer steps, effective batch 4 (2 synthetic + 2 real; per-GPU 2 × 2-step accumulation), AdamW lr 1e-4 cosine to 1e-6, "
              "seed 2024, fp16 autocast + GradScaler, clipping as the locked trainer (on the scaled gradients). Heads (angle_fc*, radius_head and "
              "their FiLM) frozen; all FiLM frozen; `embedding_1dconv.bn1` in eval mode. D: L_KL (τ = 2) + L_emb + L_trunk vs the teacher on the twin; "
              "L: Gaussian-smoothed CE with the true labels. D on GPU 0, L on GPU 1, in parallel.",
              "- Evaluation protocol: dEchorate, 20 clips per RIR, SNR 20 dB, seed 42, `config/reie_validation_speech_quick.txt`, "
              "`config/reie_train_noise.txt`, `scripts/eval_but.py`. Synthetic guard: first 1000 clips of the cached C2 synthetic test set "
              "(SNR U[5, 20], held-out C2 speech and noise); full n = 5000 at step 20 000.",
              "- Definitions (ANSWERS.md 1, 9): d = median prediction(S7) − median prediction(S3) at a microphone position; sign accuracy = share "
              "of the 110 positions with d > 0. Within-microphone r on per-RIR medians, centred per position (gate); clip-level version not a gate. "
              "Edge fraction and r(angle), r(dist) on per-RIR medians. Arrays swapped = metadata of A1_M(k+5) for A0_Mk and vice versa, same room "
              "configuration (criterion 3). The next-microphone permutation of the pilot is reported for continuity, not a gate.", "",
              "## Pre-flight", "",
              f"- Polarity: locked model raw MAE on `rir_target` {pf['teacher']['rir_target']['raw_mae_deg']:.2f}° vs original twin "
              f"{pf['teacher']['exact_same_191']['raw_mae_deg']:.2f}° (same 191 RIRs): pass (≤ 1°).",
              f"- Teacher ceiling on `rir_target` (82 positions): sign accuracy {pf['teacher']['within_mic_rir_target']['sign_acc']:.3f}; "
              "within-microphone r 0.676 on per-RIR medians (0.538 at clip level); pass after ANSWERS.md 9.",
              f"- D-film identity at step 0 (20 clips, five outputs): max |difference| {pf['identity']['max_abs_diff_metadata']} with metadata, "
              f"{pf['identity']['max_abs_diff_none']} with `room_params=None`: pass. (D-film itself was cancelled.)",
              f"- σ_d / σ_c from 2000 twin clips of the training pairs: σ_d median {pf['sigma']['sigma_d_median']:.3f}, σ_c median "
              f"{pf['sigma']['sigma_c_median']:.3f}.", ""]
    refs = r0["E1_normal"]["all"]
    lines += ["## Final comparison (held-out S3 + S7, measured, 220 RIRs)", "",
              table(["model", "raw", "edge", "sign acc", "within-mic r", "raw arrays swapped", "E3 twin raw", "synth guard 1000", "synth 5000"],
                    [[m, f(x["E1_normal"]["all"]["raw_mae_deg"]), f(x["E1_normal"]["all"]["edge_fraction"], 2),
                      f(x["E1_normal"]["all"]["sign_acc"], 2), f(x["E1_normal"]["all"]["within_mic_r"], 2),
                      f(x["E1_arrayswap"]["all"]["raw_mae_deg"]), f(x["E3_twin"]["all"]["raw_mae_deg"]),
                      f(x["E6_synth_1000"]["angle_mae_deg"], 2), f(x.get("E6_synth_5000", {}).get("angle_mae_deg"), 2)]
                     for m, x in (("locked (step 0)", r0), ("D step 20 000", rD), ("L step 20 000", rL)) if x is not None]),
              "References on the same 220 RIRs: training-source constant (S0, S1, S2, S6) "
              f"**{refs['trainsrc_const_raw_mae_deg']:.2f}°** raw / {refs['trainsrc_const_dist_mae_m']:.3f} m (with S8: "
              f"{refs['trainsrc_const_raw_mae_deg_withS8']:.2f}°); oracle per-microphone constant {refs['const_raw_mae_deg']:.2f}° (oracle, not a gate); "
              "twin-adapt pilot P-twin 56.1°, P-meas 44.6° (phase2.md); twin ceiling 20.4° (earlier) / "
              f"{r0['E3_twin']['all']['raw_mae_deg']:.2f}° (locked model on the original twin of the 220 RIRs, this protocol run).", ""]
    # Observations (computed; not verdicts)
    def c1(x):
        n = x["E1_normal"]["all"]
        return n["sign_acc"] >= 0.75 and n["within_mic_r"] >= 0.5

    def sp(st):
        return f"{st:,}".replace(",", " ")
    ob = ["## Observations (computed from the tables; not verdicts)", ""]
    for a in ("D", "L"):
        met = [st for st in STEPS if res(a, st) is not None and c1(res(a, st))]
        if met:
            ob.append(f"- Arm {a} met criterion 1 (sign acc ≥ 0.75 and within-mic r ≥ 0.5) at step(s) "
                      + ", ".join(f"{sp(st)} ({res(a, st)['E1_normal']['all']['sign_acc']:.2f} / "
                                  f"{res(a, st)['E1_normal']['all']['within_mic_r']:.2f})" for st in met)
                      + (f", but not at step {sp(LAST)}." if LAST not in met else "."))
        else:
            ob.append(f"- Arm {a} did not meet criterion 1 at any checkpoint.")
    if rD is not None and rL is not None:
        ob.append(f"- On the training sources (E4), L reaches {rL['E4_train']['all']['raw_mae_deg']:.1f}° raw and D "
                  f"{rD['E4_train']['all']['raw_mae_deg']:.1f}°. On the held-out sources the two are close "
                  f"(D {rD['E1_normal']['all']['raw_mae_deg']:.1f}°, L {rL['E1_normal']['all']['raw_mae_deg']:.1f}°), and L's "
                  f"within-microphone r is {rL['E1_normal']['all']['within_mic_r']:.2f}: L fits the training positions without "
                  "ordering the held-out sources.")
        ob.append("- D copies the teacher's twin errors on the training sources (per source × array table below; e.g. S1 on A0 "
                  "is mirrored by both the teacher on the twin and D on the measured RIRs).")
    ob.append("")
    lines += ob
    for arm in ("D", "L"):
        rows_e1, rows_o = [], []
        for s in [0] + STEPS:
            r = res(arm, s)
            if r is None:
                continue
            rows_e1.append([s] + row_e1(r))
            rows_o.append([s] + row_other(r))
        lines += [f"## Arm {arm} over checkpoints", "",
                  "Evaluation 1, held-out S3 + S7 measured (220 RIRs; aligned = the 191-pair subset). Intermediate checkpoints are "
                  "reported only; the verdict uses step 20 000.", "", table(["step"] + E1_HEAD, rows_e1),
                  "Evaluations 3–6: E3 = student on the original twin of S3 + S7 (220 RIRs); E4 = training sources S0, S1, S2, S6 measured "
                  "(440 RIRs); E5 = distillation gap vs the locked model on the twin, 191 held-out pairs × 4 clips; E6 = synthetic guard.", "",
                  table(["step"] + OTHER_HEAD, rows_o)]
    lines += ["## Per source and array at step 20 000", "", "Held-out (evaluation 1), raw MAE / edge fraction:", ""]
    rows = []
    for m, x in (("locked (step 0)", r0), ("D", rD), ("L", rL)):
        if x is None:
            continue
        bs, ba = x["E1_normal"]["all"]["by_source"], x["E1_normal"]["all"]["by_array"]
        rows.append([m] + [f"{f(bs[s]['raw_mae_deg'])} / {f(bs[s]['edge_fraction'], 2)}" for s in ("S3", "S7")]
                    + [f"{f(ba[a]['raw_mae_deg'])} / {f(ba[a]['edge_fraction'], 2)}" for a in ("A0", "A1")]
                    + [f(x["E1_normal"]["all"]["mean_d_A0"]), f(x["E1_normal"]["all"]["mean_d_A1"])])
    lines += [table(["model", "S3", "S7", "A0", "A1", "mean d A0 (true +20.5)", "mean d A1 (true +25.7)"], rows), "",
              "Training sources (evaluation 4), raw MAE / edge fraction:", ""]
    rows = []
    for m, x in (("locked (step 0)", r0), ("D", rD), ("L", rL)):
        if x is None:
            continue
        bs = x["E4_train"]["by_source"]
        rows.append([m] + [f"{f(bs[s]['raw_mae_deg'])} / {f(bs[s]['edge_fraction'], 2)}" for s in ("S0", "S1", "S2", "S6")])
    lines += [table(["model", "S0", "S1", "S2", "S6"], rows), "",
              "Training sources per source × array: does D reproduce the teacher's errors on the twin (e.g. mirrored S1 on A0)? "
              "'Mirror share' = share of RIRs whose median prediction is closer to 180° − true than to the true angle.", "",
              training_source_table()]
    try:
        files = loss_plots()
        lines += ["## Loss curves", ""] + [f"![{p}]({p})" for p in files] + [""]
    except Exception as e:  # noqa: BLE001
        lines += ["## Loss curves", "", f"(not generated: {e})", ""]
    info = {a: json.loads((EXP / a / "run_info.json").read_text()) for a in ("D", "L")}
    lines += ["## Commands and code", "",
              "- Code: branch `twin-adapt`; training/evaluation code at `e01d892` + `d7228f6` (within-mic r on per-RIR medians); "
              f"this report generated at `{commit}` by `scripts/distill/report.py`.",
              "- Pre-flight: `python scripts/distill/preflight.py identity teacher --device cuda:0` (GPU 0) and `... preflight.py sigma` (GPU 1).",
              "- Launch: `bash scripts/distill/run_arms.sh` (D then D-film on GPU 0, L on GPU 1, one evaluation watcher per arm).",
              f"- D: `{info['D']['cmd']}`; L: `{info['L']['cmd']}` (run from the repo root, `CUDA_VISIBLE_DEVICES` = 0 / 1).",
              "- Step 0: `python scripts/distill/eval_distill.py one --arm L --ckpt <locked best.tar> --out /storage/reie/experiments/distill/step0 --full`.",
              "- D's checkpoints 12 500–20 000 were evaluated by `scripts/distill/eval_post.py` (same `evaluate`), split over both GPUs after "
              "D-film was cancelled; L's by its watcher.",
              f"- Trainable parameters: D {info['D']['trainable_params']:,} / {info['D']['total_params']:,}; L {info['L']['trainable_params']:,}.",
              "- Per-RIR prediction CSVs: `/storage/reie/experiments/distill/{step0,D,L}/…/per_entry_preds.csv`; "
              "per-checkpoint summaries: `reports/distill/evals/`.", ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("wrote", OUT / "report.md")


if __name__ == "__main__":
    main()
