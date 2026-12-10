#!/usr/bin/env python3
"""Distill-CV final report (EXPERIMENTS_DISTILL_CV.md section 7) -> reports/distill-cv/report.md.
Reads the per-run results (<EXP>/f<k>/<arm>/evals/step{2500,5000}/results.json), the step-0 references and the
section-5 analysis of cv_tables.update (re-run here so the report and analysis.json agree)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT  # noqa: E402
from cv_data import EXP, FOLDS_JSON  # noqa: E402
from cv_tables import ARMS, COMPARISONS, REPORT, _res, update  # noqa: E402


def f(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{d}f}"


def table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)


def verdict_lines(an, label):
    out = []
    for arm in ARMS:
        a = an["arms"][arm]
        out.append(f"- **{arm}: {'generalizes' if a['generalizes'] else 'does not generalize'}** ({label}): unit-correct in "
                   f"{a['units_correct']} of {an['n_units']} (needs ≥ {a['needed_correct']}), mean within-microphone r "
                   f"{a['mean_within_mic_r']:+.2f} (needs ≥ 0.40); mean raw {a['mean_raw']:.1f}° against the training-source "
                   f"constant {a['mean_const_raw']:.1f}°.")
    for x, y in COMPARISONS:
        c1, c2 = an["comparisons"][f"{x} > {y}"], an["comparisons"][f"{y} > {x}"]
        res_ = f"{x} better" if c1["better"] else f"{y} better" if c2["better"] else "neither better"
        out.append(f"- **{x} vs {y}: {res_}** — {x}'s r higher in {c1['units_higher_r']} of {an['n_units']} units, lower in "
                   f"{c1['units_lower_r']}; mean difference {c1['mean_r_difference']:+.3f} (needs ≥ 9 units and ≥ 0.20); sign test "
                   f"p = {c1['sign_test_p_two_sided_descriptive']:.2f} (descriptive).")
    return out


def main():
    t, a_all, a_rel = update(log_wandb=False)
    fj = json.loads(FOLDS_JSON.read_text())
    counts = json.loads((EXP / "counts.json").read_text())
    commit = subprocess.run(["git", "-C", str(PROJECT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = ["# Distill-CV: distillation vs labels vs both, six folds of held-out source pairs", "",
         "Written by the worker. Plan: `reports/distill-cv/EXPERIMENTS_DISTILL_CV.md`. Judged at step 5 000. Unit = one fold × one "
         "array (A0, A1): 12 units. Criteria fixed in advance (section 5).", "",
         "## Verdicts (all 12 units)", ""] + verdict_lines(a_all, "all units") + \
        ["", "## Secondary: teacher-reliable units only", "",
         f"Units where the teacher (locked model on the twin) orders the held-out pair correctly: {a_rel['n_units']} of 12 "
         f"(not: {', '.join(t.loc[~t.teacher_correct.astype(bool), 'unit'])}).", ""] + verdict_lines(a_rel, "teacher-reliable units") + [""]
    # summary per arm
    rows = []
    for name, ck, cr, craw in (("locked (step 0)", "locked_correct", "locked_r", "locked_raw"),
                               ("teacher on twin (ceiling)", "teacher_correct", "teacher_r", None)):
        rows.append([name, f"{int(t[ck].astype(bool).sum())} / 12", f(t[cr].mean(), 2), f(t[cr].median(), 2),
                     f(t[craw].mean()) if craw else "–", "–", "–"])
    for arm in ARMS:
        rows.append([arm, f"{int(t[f'{arm}_correct'].astype(bool).sum())} / 12", f(t[f"{arm}_r"].mean(), 2), f(t[f"{arm}_r"].median(), 2),
                     f(t[f"{arm}_raw"].mean()), f(t[f"{arm}_memo_raw"].mean()), f(t[f"{arm}_synth"].mean(), 2)])
    rows.append(["training-source constant", "–", "–", "–", f(t.const_raw.mean()), "–", "–"])
    L += ["## Summary over the 12 units (step 5 000)", "",
          table(["model", "units correct", "mean within-mic r", "median within-mic r", "mean raw °", "mean memorisation raw °",
                 "mean synthetic guard °"], rows),
          "Synthetic guard of the locked model on the same 1000 clips: 19.26°.", ""]
    # folds
    rows = []
    for fo in fj["folds"]:
        c = counts["folds"][str(fo["fold"])]
        rows.append([f"f{fo['fold']}", "+".join(fo["heldout"]), ", ".join(fo["train"]), c["candidates"], c["kept"],
                     ", ".join(f"{k} {v}" for k, v in c["dropped_by_source_array"].items())])
    L += ["## Folds and training pairs", "",
          "All 15 source pairs differ by ≥ 10° on both arrays (median over positions); the first lexicographic choice of 6 pairs "
          "with every source held out exactly twice:", "",
          table(["fold", "held out", "training sources", "aligned candidates (A0+A1)", "kept after teacher filter", "dropped by source_array"], rows)]
    # unit table per arm with details
    for arm in ARMS:
        rows = []
        for fo in fj["folds"]:
            k = fo["fold"]
            r, r25, r0 = _res(k, arm, 5000), _res(k, arm, 2500), _res(k, "locked", 0)
            for arr in ("A0", "A1"):
                h, h25 = r["heldout"][arr], r25["heldout"][arr]
                rows.append([f"f{k}-{arr}", "+".join(fo["heldout"]), f(h["unit_correct"]), f(h["pair_order_acc"], 2),
                             f(h["within_mic_r"], 2), f(h["raw_mae_deg"]), f(h["raw_mae_deg_rir_median"]), f(h["fold_mae_deg"]),
                             f(h["dist_mae_m"], 2), f(h["edge_fraction"], 2), f(r["arrayswap"][arr]["raw_mae_deg"]),
                             f(r["trainsrc_const"][arr]["raw_mae_deg"]), f(r["train_memo"][arr]["raw_mae_deg"]),
                             f(h25["within_mic_r"], 2), f(r["synth_1000"]["angle_mae_deg"], 2)])
        L += [f"## Arm {arm}: per unit", "",
              table(["unit", "held out", "correct", "order acc", "within-mic r", "raw °", "raw RIR-med °", "folded °", "dist m", "edge",
                     "raw arrays swapped °", "training-source constant °", "memorisation raw °", "within-mic r at 2 500", "synth guard °"], rows)]
    # references per unit
    rows = []
    for fo in fj["folds"]:
        r0 = _res(fo["fold"], "locked", 0)
        for arr in ("A0", "A1"):
            h, tw = r0["heldout"][arr], r0["teacher_twin"][arr]
            rows.append([f"f{fo['fold']}-{arr}", f(h["unit_correct"]), f(h["pair_order_acc"], 2), f(h["within_mic_r"], 2), f(h["raw_mae_deg"]),
                         f(h["edge_fraction"], 2), f(tw["unit_correct"]), f(tw["pair_order_acc"], 2), f(tw["within_mic_r"], 2), f(tw["raw_mae_deg"])])
    L += ["## References per unit", "",
          table(["unit", "locked correct", "locked order", "locked r", "locked raw °", "locked edge", "teacher correct", "teacher order",
                 "teacher r", "teacher raw °"], rows)]
    # per source pooled
    L += ["## Per held-out source (step 5 000, raw ° per arm; both arrays)", ""]
    rows = []
    for fo in fj["folds"]:
        for src in fo["heldout"]:
            row = [f"f{fo['fold']}", src]
            for arm in ARMS:
                r = _res(fo["fold"], arm, 5000)
                row.append(f(r["heldout"]["pooled"]["by_source"][src]["raw_mae_deg"]))
            r0 = _res(fo["fold"], "locked", 0)
            row.append(f(r0["heldout"]["pooled"]["by_source"][src]["raw_mae_deg"]))
            rows.append(row)
    L += [table(["fold", "source", *ARMS, "locked"], rows)]
    L += ["## Commands and code", "",
          f"- Code: branch `twin-adapt`; report generated at `{commit}` by `scripts/distill/cv_report.py`.",
          "- Data: `python scripts/distill/cv_data.py folds`, `... trees`, `... filter` (teacher predictions: the locked model on "
          "`/storage/reie/data/distill-cv-eval/twin_all`, 607 aligned pairs × 20 clips).",
          "- References: `python scripts/distill/cv_eval.py step0` (locked-model predictions reused from the D-big step-0 run, same protocol).",
          "- Runs: `python scripts/distill/cv_queue.py --gpu 0` and `--gpu 1` (D and L folds 1–6, then DL); each run "
          "`train_distill.py --arm D|L|DL --pairs <EXP>/f<k>/pairs_train.csv --heldout Sa Sb --steps 5000 --ckpt-every 2500`; "
          "evaluation `cv_eval.evaluate` at 2 500 and 5 000.",
          "- Per-RIR predictions: `/storage/reie/experiments/distill-cv/f<k>/<arm>/evals/step<N>/{heldout_normal,heldout_arrayswap,train_normal}/per_entry_preds.csv`.",
          "- W&B: project `rec-rir-localization`, group `distill-cv`, runs `cv-f<k>-<arm>` and `cv-summary` (unit tables).", ""]
    (REPORT / "report.md").write_text("\n".join(L))
    print("wrote", REPORT / "report.md")


if __name__ == "__main__":
    main()
