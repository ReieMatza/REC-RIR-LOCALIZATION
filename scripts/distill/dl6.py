#!/usr/bin/env python3
"""Handoff 3, task 4: the learning curve on all six folds with a consistent schedule.

Runs (part "C6", reports/data-limit/subsets_f346.json; trained by `dl_run.py queue --which C6`, arm D exactly as the
data-limit C runs: 2 500 steps, cosine 1e-4 -> 1e-6 over 2 500 steps, teacher filter, per-GPU batch 2 x 2-step
accumulation, W&B group data-limit):
  - lc-f<k>-n4, k = 1..6: a fresh 2 500-step run with the fold's four training sources;
  - f3, f4, f6, k = 1, 2, 3, two subsets each, drawn by the rule of subsets.json (k-combinations of the fold's four
    training sources in lexicographic order; numpy default_rng([2026, fold, k]).choice(n, 2, replace=False);
    s1/s2 in ascending index order), before any training.
Pooled six-fold curve (tables6): k = 0 the locked model (distill-cv step 0) on all six folds; k = 1..3 the C runs of
f1/f2/f5 (subsets.json) and the C6 runs of f3/f4/f6; k = 4 the six lc-f<k>-n4 runs. Per k: mean within-mic r, share
of units correct, raw error (each with sd), the training-source constant (dl_const) and D - constant. Readings: the
data-limit plan section C (dl_run.reading) and the task-1 rule (dl_const.reading). The distill-cv D runs at step
2 500 (the old k = 4 points) are listed for comparison only.

Usage (repo root):  $PY scripts/distill/dl6.py subsets | tables
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dl_const  # noqa: E402
import dl_run  # noqa: E402
from dl_run import CV_EXP, EXP, OUT, STEPS, fold, md  # noqa: E402

NEW_FOLDS = (3, 4, 6)
ALL_FOLDS = (1, 2, 3, 4, 5, 6)


def subsets6():
    assert not dl_run.SUBSETS6.exists(), "subsets_f346.json exists; never redraw after launching"
    runs = []
    for k in ALL_FOLDS:
        f = fold(k)
        runs.append({"name": f"lc-f{k}-n4", "part": "C6", "fold": k, "n": 4, "subset": None, "heldout": f["heldout"],
                     "train": list(f["train"]), "pool": list(f["train"])})
    for k in NEW_FOLDS:
        pool = fold(k)["train"]
        for n in (1, 2, 3):
            combos = [list(c) for c in itertools.combinations(pool, n)]
            pick = np.random.default_rng([2026, k, n]).choice(len(combos), size=2, replace=False)
            for s, i in enumerate(sorted(int(x) for x in pick), start=1):
                runs.append({"name": f"lc-f{k}-n{n}-s{s}", "part": "C6", "fold": k, "n": n, "subset": s,
                             "heldout": fold(k)["heldout"], "train": combos[i], "pool": pool})
    for r in runs:
        p = pd.read_csv(CV_EXP / f"f{r['fold']}" / "pairs_train.csv")
        p = p[p.source.isin(r["train"])]
        r["pairs_after_filter"] = int(len(p))
        r["pairs_by_source_array"] = {f"{s}_{a}": int(v) for (s, a), v in p.groupby(["source", p.mic.str[:2]]).size().items()}
    out = {"rule": "Handoff 3 task 4. lc-f<k>-n4: all four training sources of fold k (k = 1..6). f3, f4, f6 and k in 1, 2, 3: "
                   "the k-combinations of the fold's four training sources in lexicographic order; "
                   "numpy.random.default_rng([2026, fold, k]).choice(n_combinations, 2, replace=False); s1/s2 = the two picks in "
                   "ascending index order (the rule of subsets.json). Drawn before any training.",
           "runs": runs}
    dl_run.SUBSETS6.write_text(json.dumps(out, indent=1))
    for r in runs:
        print(r["name"], "+".join(r["train"]), r["pairs_after_filter"])


def _rows(x, name, n, subset, part):
    out = []
    for u in ("A0", "A1"):
        h = x["heldout"][u]
        out.append({"name": name, "part": part, "fold": x["fold"], "n": n, "subset": subset, "unit": f"f{x['fold']}-{u}",
                    "correct": h["unit_correct"], "order": h["pair_order_acc"], "r": h["within_mic_r"],
                    "raw": h["raw_mae_deg_rir_median"], "coverage": x["coverage_share"][u],
                    "synth": x["synth_1000"]["angle_mae_deg"]})
    return out


def unit_rows6():
    rows, ref = [], []
    for k in ALL_FOLDS:
        r0 = json.loads((CV_EXP / f"f{k}" / "step0" / "results.json").read_text())
        rows += _rows({**r0, "fold": k, "coverage_share": {u: 0.0 for u in ("A0", "A1", "pooled")}}, f"locked-f{k}", 0, None, "locked")
        p4 = CV_EXP / f"f{k}" / "D" / "evals" / "step2500"
        if (p4 / "results.json").exists():
            r4 = json.loads((p4 / "results.json").read_text())
            f = fold(k)
            cov = dl_run.heldout_and_coverage(p4 / "heldout_normal" / "per_entry_preds.csv",
                                              {"heldout": f["heldout"], "train": f["train"]})["coverage_share"]
            ref += _rows({**r4, "fold": k, "coverage_share": cov}, f"cv-f{k}-D@2500", 4, None, "cv")
    for r in dl_run.runs():
        if r["part"] not in ("C", "C6"):
            continue
        rp = dl_run.run_dir(r) / "evals" / f"step{STEPS}" / "results.json"
        if rp.exists():
            x = json.loads(rp.read_text())
            if "synth_1000" in x:
                rows += _rows(x, r["name"], r["n"], r.get("subset"), r["part"])
    return pd.DataFrame(rows), pd.DataFrame(ref)


def curve6(t):
    return t.groupby("n").agg(n_units=("r", "size"), n_folds=("fold", "nunique"), mean_r=("r", "mean"), sd_r=("r", "std"),
                              share_correct=("correct", "mean"), mean_raw=("raw", "mean"), sd_raw=("raw", "std"),
                              mean_const_raw=("const_raw", "mean"), mean_D_minus_const=("D_minus_const", "mean"),
                              sd_D_minus_const=("D_minus_const", "std"), mean_coverage=("coverage", "mean"),
                              mean_synth=("synth", "mean")).reset_index()


def plot6(t, c, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, GRAY = "#257de0", "#8a8a8a"
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), dpi=150)
    for ax, col, lab in zip(axs, ("r", "correct", "raw"), ("within-microphone r", "share of units correct", "raw error (°)")):
        jit = (t.subset.fillna(1.5) - 1.5) * 0.12
        ax.scatter(t.n + jit, t[col].astype(float), s=12, color=BLUE, alpha=0.3, linewidths=0)
        m = t.groupby("n")[col].apply(lambda v: v.astype(float).mean())
        ax.plot(m.index, m.values, color=BLUE, lw=2, marker="o", label="D")
        if col == "raw":
            ax.plot(c.n, c.mean_const_raw, color=GRAY, lw=2, marker="s", label="training-source constant")
            ax.legend(frameon=False, fontsize=7)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_title(lab, fontsize=9, loc="left")
        ax.grid(alpha=0.3, axis="y")
        ax.set_xlabel("training sources k (0 = locked, 4 = lc-f<k>-n4)", fontsize=7)
    n_f = t[t.n.isin([1, 2, 3, 4])].fold.nunique()
    fig.suptitle(f"Learning curve, arm D, {n_f} folds so far (dots: units; line: mean)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report_files():
    return [OUT / f for f in ("interim.md", "lc6_units.csv", "lc6_curve.csv", "learning_curve_6fold.png", "subsets_f346.json")
            if (OUT / f).exists()]


def tables6(log_wandb=True):
    subsets = {r["name"]: r["train"] for r in dl_run.runs()}
    t0, ref = unit_rows6()
    t = dl_const.build(t0, subsets)
    c = curve6(t)
    v, txt = dl_run.reading(c)
    cv, ctxt = dl_const.reading(c)
    t.to_csv(OUT / "lc6_units.csv", index=False)
    c.to_csv(OUT / "lc6_curve.csv", index=False)
    plot6(t, c, OUT / "learning_curve_6fold.png")
    c6 = [r for r in dl_run.runs() if r["part"] == "C6"]
    done = {r["name"] for r in c6 if (dl_run.run_dir(r) / "evals" / f"step{STEPS}" / "results.json").exists()
            and "synth_1000" in json.loads((dl_run.run_dir(r) / "evals" / f"step{STEPS}" / "results.json").read_text())}
    per_fold = ", ".join(f"f{k} {sum(1 for r in c6 if r['fold'] == k and r['name'] in done)}/{sum(1 for r in c6 if r['fold'] == k)}"
                         for k in ALL_FOLDS)
    L = ["# Data-limit: interim, six-fold learning curve (handoff 3, task 4)", "",
         f"Regenerated by `scripts/distill/dl6.py tables` after every finished run. New runs evaluated: {len(done)}/{len(c6)} "
         f"({per_fold}). The three-fold curve (f1, f2, f5) and its readings are in `report.md`.", "",
         f"**Data-limit plan C reading so far (six-fold, fixed rule): {v}.** {txt}", "",
         f"**Task-1 reading so far (D ≥ 10° below the constant at every k ≥ 2): {cv}.** {ctxt}", "",
         "## Pooled curve", "",
         "k = 0: locked model on each fold's held-out pair; k = 1–3: two subsets per fold (f1/f2/f5 from `subsets.json`, "
         "f3/f4/f6 from `subsets_f346.json`); k = 4: the fresh 2 500-step runs `lc-f<k>-n4`. Units = fold × array. raw = mean "
         "over units of the per-RIR-median raw error (°, 20 clips per RIR); const = training-source constant of the run's "
         "subset (task 1).", "",
         md(c, digits={"n": 0, "n_units": 0, "n_folds": 0}), "", "![learning_curve_6fold.png](learning_curve_6fold.png)", "",
         "## Units", "", md(t.sort_values(["n", "fold", "subset", "unit"], na_position="first"),
                            ["name", "n", "unit", "train", "correct", "order", "r", "raw", "const_raw", "D_minus_const", "coverage", "synth"]), ""]
    if len(ref):
        L += ["## For comparison only: the old k = 4 points (distill-cv D, 5 000-step cosine, evaluated at step 2 500)", "",
              md(ref, ["name", "unit", "correct", "order", "r", "raw", "synth"]), ""]
    (OUT / "interim.md").write_text("\n".join(L))
    if log_wandb:
        try:
            import wandb
            wb = wandb.init(project="rec-rir-localization", id="lc6-summary", name="lc6-summary", group="data-limit",
                            job_type="analysis", resume="allow", dir=str(EXP))
            wb.log({"learning_curve_6fold": wandb.Table(dataframe=c),
                    "lc6_units": wandb.Table(dataframe=t.astype(object).where(t.notna(), None)),
                    "learning_curve_6fold_plot": wandb.Image(str(OUT / "learning_curve_6fold.png"))})
            wb.summary["C_reading"], wb.summary["C_detail"] = v, txt
            wb.summary["const_reading"], wb.summary["const_detail"] = cv, ctxt
            wb.finish()
        except Exception as e:
            print(f"W&B logging failed: {e!r}", flush=True)
    return t, c, (v, txt), (cv, ctxt), ref


def report6():
    import subprocess
    t, c, (v, txt), (cv, ctxt), ref = tables6()
    commit = subprocess.run(["git", "-C", str(dl_run.PROJECT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    c6 = [r for r in dl_run.runs() if r["part"] == "C6"]
    n_done = t[t.part == "C6"].name.nunique()
    L = ["# Learning curve on all six folds (handoff 3, task 4)", "",
         "Written by the worker (`scripts/distill/dl6.py report`). Plan: `EXPERIMENTS_DATA_LIMIT.md` section C and "
         "`HANDOFF_WORKER3.md` tasks 1 and 4. Arm D, 2 500 steps (cosine 1e-4 → 1e-6 over 2 500 steps), teacher filter, "
         "per-GPU batch 2 × 2-step accumulation (effective batch 4) on one GPU per run (RTX A5000 24 GB; the last four runs, "
         "f4 and f6 at k = 3, on one RTX 6000 Ada 48 GB, same settings), W&B group `data-limit`.", "",
         f"{n_done} of {len(c6)} new runs evaluated" + ("" if n_done == len(c6) else " (**incomplete**)") + ".", "",
         "## Readings (rules fixed in advance)", "",
         f"- **Data-limit plan C, six folds: {v}.** {txt}.",
         f"- **Task 1 rule, six folds (D's raw error at least 10° below the training-source constant at every k ≥ 2): {cv}.** {ctxt}.",
         "", "## Pooled curve (units = fold × array; 12 units per k and subset)", "",
         "k = 0: locked model (epoch 40) on each fold's held-out pair. k = 1–3: two subsets per fold (f1, f2, f5: "
         "`subsets.json`, trained by the previous worker on 48 GB GPUs; f3, f4, f6: `subsets_f346.json`, workers 3 and 4). "
         "k = 4: `lc-f<k>-n4`, fresh 2 500-step runs with all four training sources. Evaluation: held-out pair of the fold, "
         "20 clips per RIR, SNR 20 dB, seed 42, per array; raw = per-RIR-median raw error (°); const = training-source "
         "constant (task 1) of the run's subset on the same RIRs; synth = synthetic guard on 1 000 clips (°).", "",
         md(c, digits={"n": 0, "n_units": 0, "n_folds": 0}), "", "![learning_curve_6fold.png](learning_curve_6fold.png)", "",
         "## Units", "", md(t.sort_values(["n", "fold", "subset", "unit"], na_position="first"),
                            ["name", "n", "unit", "train", "correct", "order", "r", "raw", "const_raw", "D_minus_const", "coverage", "synth"]), ""]
    if len(ref):
        L += ["## The old k = 4 points, for comparison only", "",
              "distill-cv D runs (5 000-step cosine) evaluated at step 2 500, which the three-fold curve used as k = 4.", "",
              md(ref, ["name", "unit", "correct", "order", "r", "raw", "synth"]), ""]
    L += ["## Commands", "", "```", "PY=/storage/reie/.venv_custom_ssh/bin/python",
          "$PY scripts/distill/dl6.py subsets                       # subsets_f346.json (before training)",
          "$PY scripts/distill/dl_run.py queue --gpu 0 --which C6 &  # one worker per GPU: train, evaluate (serially:",
          "$PY scripts/distill/dl_run.py queue --gpu 1 --which C6 &  #   24 GB), W&B sync, STATUS line, dl6 tables, push",
          "$PY scripts/distill/dl6.py report                        # this report", "```", "",
          f"Runs: the new C6 runs are written to `/storage/reie/experiments/data-limit/spk/<name>` (dl_run.run_dir files every non-C part under spk/), with symlinks `data-limit/lc/<name>`; f1/f2/f5 k = 1–3 runs in `data-limit/lc/<name>`. Commit at generation: `{commit}`."]
    (OUT / "report_6fold.md").write_text("\n".join(L) + "\n")
    return v, txt, cv, ctxt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subsets", "tables", "report"])
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    if a.cmd == "subsets":
        subsets6()
    elif a.cmd == "report":
        print(report6())
    else:
        tables6(log_wandb=not a.no_wandb)
