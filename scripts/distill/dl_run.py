#!/usr/bin/env python3
"""Data-limit C (learning curve) and D (loudspeaker-type ablation), reports/data-limit/EXPERIMENTS_DATA_LIMIT.md.

Arm D only, exactly as the distill-cv D arm except 2 500 steps (cosine 1e-4 -> 1e-6 over 2 500 steps). Training
pairs = the fold's teacher-filtered distill-cv pairs restricted to the run's training sources.

Commands:
  subsets          draw the C subsets (folds f1, f2, f5; k = 1, 2, 3 of the fold's four training sources; two
                   subsets per k; numpy default_rng([2026, fold, k]) picks 2 of the k-combinations listed in
                   lexicographic order) and the D subsets; write reports/data-limit/subsets.json
  queue --gpu G    worker: C runs ordered by k (k = 1 for all folds, then 2, then 3), then the D runs; atomic claims,
                   so two workers (GPU 0, GPU 1) share the list; per run: W&B sync (group data-limit), training,
                   evaluation at step 2 500 (in the background on the same GPU while the next run trains), STATUS line,
                   tables (interim.md, W&B table of the pooled curve), push
  tables           rebuild the curve, interim.md and the W&B summary from what exists
Evaluation per run (step 2 500): held-out pair of the fold, 20 clips per RIR, per array: unit correct, order
accuracy, within-microphone r, raw (per-RIR median); coverage share (A's "inside", for this run's training
sources); synthetic guard on 1000 clips; D runs also the omnidirectional held-out source alone (per-RIR median raw,
edge fraction). k = 4 = the distill-cv D run of the fold at step 2 500; k = 0 = the locked model.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT  # noqa: E402
from cv_data import EXP as CV_EXP, TREES, load_folds  # noqa: E402

EXP = Path("/storage/reie/experiments/data-limit")
OUT = PROJECT / "reports/data-limit"
SUBSETS = OUT / "subsets.json"
LC_FOLDS = (1, 2, 5)
STEPS = 2500
PY = "/storage/reie/.venv_custom_ssh/bin/python"
OMNI = ("S6", "S7")
SPK = [{"fold": 5, "variant": "with", "train": ["S0", "S1", "S6"]}, {"fold": 5, "variant": "without", "train": ["S0", "S1", "S2"]},
       {"fold": 4, "variant": "with", "train": ["S0", "S1", "S7"]}, {"fold": 4, "variant": "without", "train": ["S0", "S1", "S2"]}]


def fold(k):
    return next(f for f in load_folds() if f["fold"] == k)


# ------------------------------------------------------------------------------------------------ subsets
def subsets():
    runs = []
    for k in LC_FOLDS:
        pool = fold(k)["train"]
        for n in (1, 2, 3):
            combos = [list(c) for c in itertools.combinations(pool, n)]
            pick = np.random.default_rng([2026, k, n]).choice(len(combos), size=2, replace=False)
            for s, i in enumerate(sorted(int(x) for x in pick), start=1):
                runs.append({"name": f"lc-f{k}-n{n}-s{s}", "part": "C", "fold": k, "n": n, "subset": s,
                             "heldout": fold(k)["heldout"], "train": combos[i], "pool": pool})
    for d in SPK:
        f = fold(d["fold"])
        assert set(d["train"]) <= set(f["train"])
        same = [r["name"] for r in runs if r["fold"] == d["fold"] and sorted(r["train"]) == sorted(d["train"])]
        runs.append({"name": f"spk-f{d['fold']}-{d['variant']}", "part": "D", "fold": d["fold"], "n": len(d["train"]),
                     "variant": d["variant"], "heldout": f["heldout"], "train": d["train"], "pool": f["train"],
                     "reuse": same[0] if same else None})
    for r in runs:  # training pairs after the teacher filter
        p = pd.read_csv(CV_EXP / f"f{r['fold']}" / "pairs_train.csv")
        p = p[p.source.isin(r["train"])]
        r["pairs_after_filter"] = int(len(p))
        r["pairs_by_source_array"] = {f"{s}_{a}": int(v) for (s, a), v in p.groupby(["source", p.mic.str[:2]]).size().items()}
    out = {"rule": "C: per fold (f1, f2, f5) and k in 1, 2, 3, the k-combinations of the fold's four training sources in "
                   "lexicographic order; numpy.random.default_rng([2026, fold, k]).choice(n_combinations, 2, replace=False); "
                   "s1/s2 = the two picks in ascending index order. D: fixed by the plan.",
           "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    SUBSETS.write_text(json.dumps(out, indent=1))
    for r in runs:
        print(r["name"], r["train"], r["pairs_after_filter"], r.get("reuse"))


SUBSETS6 = OUT / "subsets_f346.json"  # handoff 3, task 4 (part "C6": f3/f4/f6 k = 1-3 and lc-f<k>-n4); see dl6.py


def runs():
    rs = json.loads(SUBSETS.read_text())["runs"]
    if SUBSETS6.exists():
        rs += json.loads(SUBSETS6.read_text())["runs"]
    return rs


def run_dir(r):
    return EXP / ("lc" if r["part"] == "C" else "spk") / r["name"]


# ------------------------------------------------------------------------------------------------ evaluation
def coverage_share(df_rir, train_sources):
    from dl_ab import truth
    tr = truth()
    tr = tr[tr.source.isin(train_sources)]
    by = tr.groupby(["room", "mic"]).angle_deg.apply(list).to_dict()
    ins = [min(by[(r.room, r.mic)]) <= r.t <= max(by[(r.room, r.mic)]) for r in df_rir.itertuples()]
    return float(np.mean(ins))


def rir_table(csv, heldout):
    from scripts.twin_adapt.eval_ckpt import load_preds
    df = load_preds(csv)
    df = df[df.source.isin(heldout) & df.array.isin(["A0", "A1"])]
    g = df.groupby("rir_path").agg(p=("pred_angle_deg", "median"), t=("gt_angle_deg", "first"), room=("room", "first"),
                                   mic=("mic", "first"), source=("source", "first"), array=("array", "first")).reset_index()
    return df, g


def evaluate(r, ckpt: Path, out: Path, dev: str):
    from big_eval import dech
    from cv_eval import unit_metrics
    from eval_distill import synth
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    res.update(name=r["name"], fold=r["fold"], n=r["n"], train_sources=r["train"], heldout_sources=r["heldout"], ckpt=str(ckpt))
    save = lambda: rp.write_text(json.dumps(res, indent=1, default=float))  # noqa: E731
    if "heldout" not in res:
        csv = dech(ckpt, TREES / f"f{r['fold']}" / "heldout", out / "heldout_normal", "normal", dev)
        res.update(heldout_and_coverage(csv, r))
        save()
    if "synth_1000" not in res:
        res["synth_1000"] = synth("L", ckpt, dev, 1000)
        save()
    return res


def heldout_and_coverage(csv, r):
    from cv_eval import unit_metrics
    df, g = rir_table(csv, r["heldout"])
    out = {"heldout": unit_metrics(df), "coverage_share": {}}
    for u in ("A0", "A1", "pooled"):
        gg = g if u == "pooled" else g[g.array == u]
        out["coverage_share"][u] = coverage_share(gg, r["train"])
    omni = [s for s in r["heldout"] if s in OMNI]
    out["omni_heldout"] = {}
    for s in omni:
        gs = g[g.source == s]
        e = (gs.p - gs.t).abs()
        out["omni_heldout"][s] = {"raw_mae_deg_rir_median": float(e.mean()),
                                  "edge_fraction": float(((gs.p <= 10) | (gs.p >= 170)).mean()), "n_rirs": int(len(gs))}
    return out


def reference_points():
    """k = 0 (locked) and k = 4 (distill-cv D at step 2 500) for the C folds, in the same format."""
    pts = []
    for k in LC_FOLDS:
        f = fold(k)
        base = {"fold": k, "heldout_sources": f["heldout"]}
        r0 = json.loads((CV_EXP / f"f{k}" / "step0" / "results.json").read_text())
        pts.append({**base, "n": 0, "name": f"locked-f{k}", "heldout": r0["heldout"], "coverage_share": {u: 0.0 for u in ("A0", "A1", "pooled")},
                    "synth_1000": r0["synth_1000"]})
        r4 = json.loads((CV_EXP / f"f{k}" / "D" / "evals" / "step2500" / "results.json").read_text())
        csv4 = CV_EXP / f"f{k}" / "D" / "evals" / "step2500" / "heldout_normal" / "per_entry_preds.csv"
        cov = heldout_and_coverage(csv4, {"heldout": f["heldout"], "train": f["train"]})["coverage_share"]
        pts.append({**base, "n": 4, "name": f"cv-f{k}-D@2500", "heldout": r4["heldout"], "coverage_share": cov, "synth_1000": r4["synth_1000"]})
    return pts


# ------------------------------------------------------------------------------------------------ tables
def unit_rows():
    rows = []
    pts = reference_points()
    for r in runs():
        if r["part"] != "C":
            continue
        rp = run_dir(r) / "evals" / f"step{STEPS}" / "results.json"
        if rp.exists():
            x = json.loads(rp.read_text())
            if "synth_1000" in x:
                pts.append({**x, "name": r["name"], "subset": r["subset"]})
    for x in pts:
        for u in ("A0", "A1"):
            h = x["heldout"][u]
            rows.append({"name": x["name"], "fold": x["fold"], "n": x["n"], "subset": x.get("subset"), "unit": f"f{x['fold']}-{u}",
                         "correct": h["unit_correct"], "order": h["pair_order_acc"], "r": h["within_mic_r"],
                         "raw": h["raw_mae_deg_rir_median"], "coverage": x["coverage_share"][u], "synth": x["synth_1000"]["angle_mae_deg"]})
    return pd.DataFrame(rows)


def curve(t):
    c = t.groupby("n").agg(n_units=("r", "size"), mean_r=("r", "mean"), sd_r=("r", "std"), share_correct=("correct", "mean"),
                           mean_raw=("raw", "mean"), sd_raw=("raw", "std"), mean_coverage=("coverage", "mean"),
                           mean_synth=("synth", "mean")).reset_index()
    return c


def reading(c):
    m = dict(zip(c.n, c.mean_r))
    if not all(k in m for k in (1, 2, 3, 4)):
        return "incomplete", "not all of k = 1-4 available"
    inc = m[4] > m[1]
    big = m[4] - m[2] >= 0.15
    sat = abs(m[3] - m[2]) <= 0.05 and abs(m[4] - m[2]) <= 0.05
    if inc and big:
        v = "DATA-LIMITED"
    elif sat:
        v = "SATURATED"
    else:
        v = "UNCLEAR"
    return v, (f"mean within-mic r k=1 {m[1]:+.2f}, k=2 {m[2]:+.2f}, k=3 {m[3]:+.2f}, k=4 {m[4]:+.2f}; k=4 > k=1: {'yes' if inc else 'no'}; "
               f"k=4 − k=2 = {m[4] - m[2]:+.2f} (≥ 0.15: {'yes' if big else 'no'}); |k=3 − k=2| = {abs(m[3] - m[2]):.2f}, "
               f"|k=4 − k=2| = {abs(m[4] - m[2]):.2f} (both ≤ 0.05: {'yes' if sat else 'no'})")


def spk_rows():
    rows = []
    for r in runs():
        if r["part"] != "D":
            continue
        src = run_dir(r) if not r.get("reuse") else EXP / "lc" / r["reuse"]
        rp = src / "evals" / f"step{STEPS}" / "results.json"
        if not rp.exists():
            continue
        x = json.loads(rp.read_text())
        if "synth_1000" not in x:
            continue
        if not x.get("omni_heldout"):  # a reused C run: compute the omni block from its predictions
            x.update(heldout_and_coverage(src / "evals" / f"step{STEPS}" / "heldout_normal" / "per_entry_preds.csv", r))
        omni = next(iter(x["omni_heldout"]))
        o = x["omni_heldout"][omni]
        rows.append({"name": r["name"], "fold": r["fold"], "variant": r["variant"], "train": ",".join(r["train"]),
                     "reused": r.get("reuse"), "omni_source": omni, "omni_raw": o["raw_mae_deg_rir_median"], "omni_edge": o["edge_fraction"],
                     **{f"{u}_{k}": x["heldout"][u][kk] for u in ("A0", "A1") for k, kk in
                        (("correct", "unit_correct"), ("order", "pair_order_acc"), ("r", "within_mic_r"), ("raw", "raw_mae_deg_rir_median"))},
                     "synth": x["synth_1000"]["angle_mae_deg"]})
    return pd.DataFrame(rows)


def spk_reading(s):
    if len(s) < 4:
        return "incomplete", f"{len(s)} of 4 runs evaluated"
    ok, parts = [], []
    for k in (5, 4):
        w = s[(s.fold == k) & (s.variant == "with")].omni_raw.iloc[0]
        wo = s[(s.fold == k) & (s.variant == "without")].omni_raw.iloc[0]
        ok.append(wo - w >= 10)
        parts.append(f"f{k}: with {w:.1f}° vs without {wo:.1f}° (difference {wo - w:+.1f}°)")
    return ("MATTERS" if all(ok) else "does NOT matter by the fixed rule"), "; ".join(parts)


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f"{x:.{d}f}"


def md(df, cols=None, digits=None):
    cols = cols or list(df.columns)
    digits = digits or {}
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(fmt(r[c], digits.get(c, 2)) if not isinstance(r[c], str) else r[c] for c in cols) + " |\n"
    return s


def plots(t, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, INK, INK2, GRID = "#257de0", "#1f1f1f", "#6b6b6b", "#e6e6e6"

    def style(ax, title, ylab):
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_ylabel(ylab, fontsize=8, color=INK2)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=7)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), dpi=150)
    for ax, col, lab in zip(axs, ("r", "correct", "raw"), ("within-microphone r", "share of units correct", "raw error (°, per-RIR median)")):
        jit = (t.subset.fillna(1.5) - 1.5) * 0.12
        ax.scatter(t.n + jit, t[col].astype(float), s=14, color=BLUE, alpha=0.35, linewidths=0)
        m = t.groupby("n")[col].apply(lambda v: v.astype(float).mean())
        ax.plot(m.index, m.values, color=BLUE, linewidth=2, marker="o", markersize=6)
        ax.set_xticks([0, 1, 2, 3, 4])
        style(ax, lab, "")
        ax.set_xlabel("training sources k (0 = locked, 4 = distill-cv D at 2 500)", fontsize=7, color=INK2)
    fig.suptitle("Learning curve, arm D, folds f1, f2, f5 (dots: units; line: mean)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150)
    ax.scatter(t.coverage, t.r, s=18, color=BLUE, alpha=0.6, linewidths=0)
    for n, g in t.groupby("n"):
        ax.text(g.coverage.mean(), g.r.mean(), f" k={n}", fontsize=7, color=INK)
    style(ax, "Within-microphone r against coverage share (units)", "within-microphone r")
    ax.set_xlabel("coverage share (held-out RIRs inside the training range at their microphone)", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "r_vs_coverage.png")
    plt.close(fig)


def tables(log_wandb=True):
    t = unit_rows()
    c = curve(t)
    v, txt = reading(c)
    s = spk_rows()
    sv, stxt = spk_reading(s)
    t.to_csv(OUT / "lc_units.csv", index=False)
    c.to_csv(OUT / "lc_curve.csv", index=False)
    if len(s):
        s.to_csv(OUT / "spk.csv", index=False)
    plots(t, c)
    done = t[t.n.isin([1, 2, 3])].groupby("n").name.nunique().to_dict()
    L = ["# Data-limit: interim (C learning curve, D loudspeaker ablation)", "",
         "Regenerated by `scripts/distill/dl_run.py tables` after every finished run. Runs done per k: "
         + ", ".join(f"k={k} {done.get(k, 0)}/6" for k in (1, 2, 3)) + f"; D runs evaluated: {len(s)}/4.", "",
         f"**C reading so far: {v}.** {txt}", "", f"**D reading so far: {sv}.** {stxt}", "",
         "## Pooled curve (6 units per subset; k = 0 locked, k = 4 distill-cv D at step 2 500)", "",
         md(c, digits={"n": 0, "n_units": 0}), "![learning_curve.png](learning_curve.png)", "![r_vs_coverage.png](r_vs_coverage.png)", "",
         "## Units", "", md(t.sort_values(["n", "fold", "subset", "unit"]), ["name", "n", "unit", "correct", "order", "r", "raw", "coverage", "synth"]), ""]
    if len(s):
        L += ["## D: loudspeaker type", "", md(s), ""]
    (OUT / "interim.md").write_text("\n".join(L))
    if log_wandb:
        try:
            import wandb
            wb = wandb.init(project="rec-rir-localization", id="lc-summary", name="lc-summary", group="data-limit",
                            job_type="analysis", resume="allow", dir=str(EXP))
            wb.log({"learning_curve": wandb.Table(dataframe=c), "lc_units": wandb.Table(dataframe=t.astype(object).where(t.notna(), None)),
                    **({"spk": wandb.Table(dataframe=s.astype(object).where(s.notna(), None))} if len(s) else {}),
                    "learning_curve_plot": wandb.Image(str(OUT / "learning_curve.png"))})
            wb.summary["C_reading"], wb.summary["C_detail"] = v, txt
            wb.summary["D_reading"], wb.summary["D_detail"] = sv, stxt
            wb.finish()
        except Exception as e:
            print(f"W&B logging failed: {e!r}", flush=True)
    return t, c, (v, txt), s, (sv, stxt)


# ------------------------------------------------------------------------------------------------ queue
def queue(gpu, which="CD"):
    from cv_queue import claim, env_for
    from eval_distill import git_push, status_line
    if which == "C6":  # a (watchdog-restarted) R1 array-swap evaluation still on the GPUs: wait, 24 GB do not hold both
        import os
        import time
        pids = Path("/storage/reie/experiments/r1-dechorate-controls/round2/arrayswap").glob("part*.pid")
        for pf in pids:
            while True:
                try:
                    os.kill(int(pf.read_text().strip()), 0)
                except (OSError, ValueError):
                    break
                time.sleep(60)
    if which == "C6":  # handoff 3 task 4: the six k = 4 runs first, then f3/f4/f6 by k
        order = sorted([r for r in runs() if r["part"] == "C6"], key=lambda r: (r["n"] != 4, r["n"], r["fold"], r["subset"] or 0))
        post = ("import dl6\ndl6.tables6()\ngit_push([dl_run.PROJECT / 'reports/twin-adapt/STATUS.md'] + dl6.report_files(), "
                "'data-limit 6-fold: {name} evaluated')")
    else:
        order = sorted([r for r in runs() if r["part"] == "C"], key=lambda r: (r["n"], r["fold"], r["subset"])) + \
            [r for r in runs() if r["part"] == "D" and not r.get("reuse")]
        post = ("dl_run.tables()\ngit_push([dl_run.PROJECT / 'reports/twin-adapt/STATUS.md'] + [dl_run.OUT / f for f in ('interim.md', "
                "'lc_units.csv', 'lc_curve.csv', 'learning_curve.png', 'r_vs_coverage.png', 'spk.csv') if (dl_run.OUT / f).exists()], "
                "'data-limit: {name} evaluated')")
    env = env_for(gpu)
    ev = None
    for r in order:
        rd = run_dir(r)
        if not claim(rd, gpu):
            continue
        done_eval = (rd / "evals" / f"step{STEPS}" / "results.json").exists() and \
            "synth_1000" in json.loads((rd / "evals" / f"step{STEPS}" / "results.json").read_text())
        if (rd / "DONE").exists() and done_eval:
            continue
        p = pd.read_csv(CV_EXP / f"f{r['fold']}" / "pairs_train.csv")
        p[p.source.isin(r["train"])].to_csv(rd / "pairs_train.csv", index=False)
        info = {"data_limit": True, "part": r["part"], "run": r["name"], "fold": r["fold"], "heldout_sources": r["heldout"],
                "train_sources": r["train"], "n_train_sources": r["n"], "subset": r.get("subset"), "variant": r.get("variant"),
                "pool": r["pool"], "pairs_after_filter": r["pairs_after_filter"], "pairs_by_source_array": r["pairs_by_source_array"],
                "wandb_group": "data-limit"}
        (rd / "run_info_extra.json").write_text(json.dumps(info, indent=1))
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(rd), "--name", r["name"], "--group", "data-limit",
                                 "--step0", str(CV_EXP / f"f{r['fold']}" / "step0" / "results.json"), "--follow",
                                 "--tags", "distill", "data-limit", f"part-{r['part']}", f"fold-{r['fold']}", f"k-{r['n']}",
                                 "--notes", f"Data-limit {r['part']}: arm D, fold {r['fold']}, training sources {', '.join(r['train'])}, 2500 steps."],
                                cwd=PROJECT, env=env, stdout=open(rd / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        if not (rd / "DONE").exists():
            cmd = [PY, "scripts/distill/train_distill.py", "--arm", "D", "--pairs", str(rd / "pairs_train.csv"), "--heldout", *r["heldout"],
                   "--steps", str(STEPS), "--ckpt-every", str(STEPS), "--extra-info", str(rd / "run_info_extra.json"),
                   "--out", str(rd), "--device", "cuda:0"]
            if (rd / "ckpt" / "latest.tar").exists():
                cmd.append("--resume")
            with open(rd / "train.log", "a") as log:
                ret = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if ret != 0 or not (rd / "DONE").exists():
                status_line(f"Data-limit {r['name']}: training BLOCKED on GPU {gpu} (see {rd}/train.log); skipped.")
                git_push([PROJECT / "reports/twin-adapt/STATUS.md"], f"data-limit: {r['name']} blocked")
                sync.terminate()
                continue
        if ev is not None:
            ev.wait()
        code = f"""
import sys, json
sys.path.insert(0, 'scripts/distill')
from pathlib import Path
import dl_run
from eval_distill import status_line, git_push
r = next(x for x in dl_run.runs() if x['name'] == {r['name']!r})
rd = dl_run.run_dir(r)
x = dl_run.evaluate(r, rd / 'ckpt' / 'step{STEPS}.tar', rd / 'evals' / 'step{STEPS}', 'cuda:0')
h = x['heldout']
om = '; '.join(f"omni {{s}} raw {{v['raw_mae_deg_rir_median']:.1f}} edge {{v['edge_fraction']:.2f}}" for s, v in x['omni_heldout'].items()) if r['part'] == 'D' else ''
status_line(f"Data-limit {{r['name']}} (fold {{r['fold']}}, train {{'+'.join(r['train'])}}, {{r['pairs_after_filter']}} pairs) step {STEPS}: "
            + "; ".join(f"{{u}} order {{h[u]['pair_order_acc']:.2f}} r {{h[u]['within_mic_r']:+.2f}} raw {{h[u]['raw_mae_deg_rir_median']:.1f}} cov {{x['coverage_share'][u]:.2f}}" for u in ('A0', 'A1'))
            + (('; ' + om) if om else '') + f"; synthetic guard {{x['synth_1000']['angle_mae_deg']:.2f}} deg.")
""" + post.format(name=r["name"]) + """
print('evaluated and reported', flush=True)
"""
        ev = subprocess.Popen([PY, "-c", code], cwd=PROJECT, env=env, stdout=open(rd / "eval.log", "a"), stderr=subprocess.STDOUT)
        print(f"GPU {gpu}: {r['name']} trained; evaluation started", flush=True)
        if which == "C6":  # 24 GB GPUs: training (~17 GB) and evaluation (~8 GB) do not fit together; evaluate first
            ev.wait()
    if ev is not None:
        ev.wait()
    print(f"GPU {gpu}: queue finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subsets", "queue", "tables"])
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--which", default="CD", choices=["CD", "C6"])
    a = ap.parse_args()
    if a.cmd == "subsets":
        subsets()
    elif a.cmd == "queue":
        queue(a.gpu, a.which)
    else:
        tables()
