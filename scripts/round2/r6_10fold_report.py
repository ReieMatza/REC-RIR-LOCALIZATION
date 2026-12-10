"""Report for the completed 10-fold dEchorate source-holdout run (R6, first version).

Run: /storage/reie/experiments/r6-dechorate-source-holdout-s2033 (heads-only few-shot of the locked model,
8 epochs, lr 1e-4; each fold holds out two of the seven sources S0,S1,S2,S3,S6,S7,S8 on A0+A1).

Inputs (no GPU): r6_per_fold_metrics.csv (written by aggregate_r6.py in that folder: raw / folded / distance MAE of
zero-shot, fine-tuned, fine-tuned with shuffled metadata, the training-source constant and the oracle constants,
with and without S8) and every fold's preds_{zero,ft}_{normal,shuffle}.csv.
Added here: pairwise order accuracy and within-microphone r on per-RIR medians (scripts/distill/big_metrics), per
fold and pooled, with and without S8. MAE pooling = mean over all held-out RIRs of all folds (weights = n).
Writes reports/round2/R6_10fold.md and reports/round2/r6_10fold.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "distill"))
sys.path.insert(0, str(ROOT))
from big_metrics import order_and_within  # noqa: E402
from scripts.twin_adapt.eval_ckpt import load_preds  # noqa: E402

RUN = Path("/storage/reie/experiments/r6-dechorate-source-holdout-s2033")
OUT = ROOT / "reports" / "round2"
MODELS = {"zero": "preds_zero_normal.csv", "ft": "preds_ft_normal.csv", "shuffle": "preds_ft_shuffle.csv"}
REFS = ("train_const", "oracle_group", "oracle_global")


def fmt(x, d=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    m = pd.read_csv(RUN / "r6_per_fold_metrics.csv").sort_values("fold")
    folds, pooled_pairs = [], {(k, s): [0, 0] for k in MODELS for s in ("all", "nos8")}
    pooled_df = {k: [] for k in MODELS}
    for _, row in m.iterrows():
        d = RUN / row.fold_dir
        rec = {"fold": int(row.fold), "held_out": row.test_srcs, "train_srcs": row.train_srcs,
               "n_train_rirs": int(row.n_train_rirs), "n_test_rirs": int(row.n_test_rirs), "s8_held": bool(row.s8_held)}
        for k in list(MODELS) + list(REFS):
            for s in ("all", "nos8"):
                for q in ("n", "ang", "fold", "rad"):
                    v = row.get(f"{k}_{s}_{q}")
                    rec[f"{k}_{s}_{q}"] = None if pd.isna(v) else float(v)
        for k, fn in MODELS.items():
            df = load_preds(d / fn)
            df["fold_id"] = int(row.fold)
            pooled_df[k].append(df)
            for s, sub in (("all", df), ("nos8", df[df.source != "S8"])):
                if len(sub) == 0:
                    rec[f"{k}_{s}_order"] = rec[f"{k}_{s}_r"] = rec[f"{k}_{s}_npairs"] = None
                    continue
                ow = order_and_within(sub)
                rec[f"{k}_{s}_order"] = ow["pair_order_acc"]
                rec[f"{k}_{s}_r"] = ow["within_mic_r"]
                rec[f"{k}_{s}_npairs"] = ow["n_pairs_compared"]
                pooled_pairs[(k, s)][0] += round(ow["pair_order_acc"] * ow["n_pairs_compared"]) if ow["n_pairs_compared"] else 0
                pooled_pairs[(k, s)][1] += ow["n_pairs_compared"]
        folds.append(rec)

    pooled = {}
    for k in list(MODELS) + list(REFS):
        for s in ("all", "nos8"):
            n = np.array([f[f"{k}_{s}_n"] or 0 for f in folds], float)
            for q in ("ang", "fold", "rad"):
                v = np.array([f[f"{k}_{s}_{q}"] if f[f"{k}_{s}_{q}"] is not None else 0 for f in folds], float)
                pooled[f"{k}_{s}_{q}"] = float((v * n).sum() / n.sum()) if n.sum() else None
            pooled[f"{k}_{s}_n"] = int(n.sum())
    for k in MODELS:
        for s in ("all", "nos8"):
            ok, n = pooled_pairs[(k, s)]
            pooled[f"{k}_{s}_order"] = ok / n if n else None
            pooled[f"{k}_{s}_npairs"] = n
            pooled[f"{k}_{s}_r_mean"] = float(np.nanmean([f[f"{k}_{s}_r"] for f in folds if f[f"{k}_{s}_r"] is not None]))
            pooled[f"{k}_{s}_units_correct"] = sum(1 for f in folds if f[f"{k}_{s}_order"] is not None and f[f"{k}_{s}_order"] > 0.5)
            pooled[f"{k}_{s}_units"] = sum(1 for f in folds if f[f"{k}_{s}_order"] is not None)
        # within-mic r over all folds' per-RIR medians, positions centred per fold
        df = pd.concat(pooled_df[k])
        df["room"] = df["room"] + "#f" + df["fold_id"].astype(str)
        pooled[f"{k}_all_r_pooled"] = order_and_within(df)["within_mic_r"]

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (OUT / "r6_10fold.json").write_text(json.dumps({"folds": folds, "pooled": pooled}, indent=1))

    P = pooled
    beats_tc = P["ft_all_ang"] < P["train_const_all_ang"]
    beats_or = P["ft_all_ang"] < P["oracle_group_all_ang"]
    verdict = (f"**Verdict: few-shot fine-tuning on held-out sources does NOT generalize.** Pooled raw error "
               f"{P['ft_all_ang']:.1f}° (zero-shot {P['zero_all_ang']:.1f}°) is "
               f"{'below' if beats_tc else 'above'} the training-source constant ({P['train_const_all_ang']:.1f}°) and "
               f"{'below' if beats_or else 'above'} the oracle per-position constant ({P['oracle_group_all_ang']:.1f}°); "
               f"within-microphone order is reversed (pair order accuracy {P['ft_all_order']:.2f}, "
               f"{P['ft_all_units_correct']}/{P['ft_all_units']} folds > 0.5; mean within-mic r {P['ft_all_r_mean']:+.2f}), "
               f"and shuffling the metadata changes little ({P['shuffle_all_ang']:.1f}°).")

    L = ["# R6 (10-fold version): dEchorate source holdout, heads-only few-shot", "",
         verdict, "",
         "Two runs carry the name R6. This is the completed **10-fold** run "
         "(`/storage/reie/experiments/r6-dechorate-source-holdout-s2033`, two sources held out per fold, A0+A1). "
         "The planner's R6 is twin-adapt phase 3 (one source held out per fold, 7 folds); folds 0-1 of that run are done "
         "and folds 2-6 are queued after data-limit. Its report will be `reports/round2/R6.md`.", "",
         "## Setup", "",
         "- Locked model (`free-mic-z-h100-miczfree-s2033/ckpt/best.tar`), heads only, 8 epochs, lr 1e-4, 8 training clips "
         "per RIR, 20 evaluation clips per RIR, no synthetic mixing (from the run's `summary.txt`).",
         "- Each fold trains on all RIRs of the 5 remaining sources (all rooms, both arrays) and tests on the 2 held-out sources.",
         "- References (from `aggregate_r6.py`): **training-source constant** = per room×microphone, the MAE-minimizing angle "
         "of the training sources' labels (the reference a model must beat); **oracle per-position constant** = the same "
         "fitted on the held-out labels themselves (oracle: it sees the test labels); oracle one constant = one angle for all.",
         "- Order metrics (added here, as in distill-big/cv): per-RIR median predictions; pair order accuracy over pairs of "
         "held-out sources at the same position with |Δθ| ≥ 10°; within-microphone r centred per position. A fold is "
         "\"correct\" if its order accuracy > 0.5.",
         "- Pooled MAE: mean over all held-out RIRs of all folds (each RIR is held out in 2-3 folds). "
         "`summary.txt` pools clip-level and gives 78.93 / 64.87 / 67.07°; the RIR-level pooling here differs by < 1°.", "",
         "## Pooled", "",
         "| | n RIRs | raw ° | folded ° | distance m | pair order | folds > 0.5 | mean within-mic r | pooled within-mic r |",
         "|---|---|---|---|---|---|---|---|---|"]
    names = {"zero": "Zero-shot (locked)", "ft": "Fine-tuned", "shuffle": "Fine-tuned, shuffled metadata",
             "train_const": "Training-source constant", "oracle_group": "Oracle per-position constant (oracle)",
             "oracle_global": "Oracle one constant (oracle)"}
    for s, lab in (("all", "all sources"), ("nos8", "without S8")):
        L.append(f"| **{lab}** | | | | | | | | |")
        for k in list(MODELS) + list(REFS):
            if k in MODELS:
                extra = (f"{fmt(P[f'{k}_{s}_order'], 2)} | {P[f'{k}_{s}_units_correct']}/{P[f'{k}_{s}_units']} | "
                         f"{P[f'{k}_{s}_r_mean']:+.2f} | " + (f"{P[f'{k}_all_r_pooled']:+.2f}" if s == "all" else "–"))
            else:
                extra = "– | – | – | –"
            L.append(f"| {names[k]} | {P[f'{k}_{s}_n']} | {fmt(P[f'{k}_{s}_ang'])} | {fmt(P[f'{k}_{s}_fold'])} | "
                     f"{fmt(P[f'{k}_{s}_rad'], 3)} | {extra} |")
    L += ["", "## Per fold (all held-out sources)", "",
          "| fold | held out | train / test RIRs | zero raw | FT raw | shuffle raw | train-const raw | oracle raw | "
          "zero folded | FT folded | FT dist | FT order | FT r | zero order | zero r |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in folds:
        L.append(f"| {f['fold']} | {f['held_out']} | {f['n_train_rirs']} / {f['n_test_rirs']} | {fmt(f['zero_all_ang'])} | "
                 f"{fmt(f['ft_all_ang'])} | {fmt(f['shuffle_all_ang'])} | {fmt(f['train_const_all_ang'])} | "
                 f"{fmt(f['oracle_group_all_ang'])} | {fmt(f['zero_all_fold'])} | {fmt(f['ft_all_fold'])} | "
                 f"{fmt(f['ft_all_rad'], 3)} | {fmt(f['ft_all_order'], 2)} | {fmt(f['ft_all_r'], 2)} | "
                 f"{fmt(f['zero_all_order'], 2)} | {fmt(f['zero_all_r'], 2)} |")
    L += ["", "## Per fold without S8 (folds that hold out S8 keep only the other source)", "",
          "| fold | held out | n RIRs | zero raw | FT raw | shuffle raw | train-const raw | oracle raw | FT order | FT r |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for f in folds:
        L.append(f"| {f['fold']} | {f['held_out']} | {f['zero_nos8_n'] and int(f['zero_nos8_n'])} | {fmt(f['zero_nos8_ang'])} | "
                 f"{fmt(f['ft_nos8_ang'])} | {fmt(f['shuffle_nos8_ang'])} | {fmt(f['train_const_nos8_ang'])} | "
                 f"{fmt(f['oracle_group_nos8_ang'])} | {fmt(f['ft_nos8_order'], 2)} | {fmt(f['ft_nos8_r'], 2)} |")
    nb = sum(1 for f in folds if f["ft_all_ang"] < f["train_const_all_ang"])
    nz = sum(1 for f in folds if f["ft_all_ang"] < f["zero_all_ang"])
    L += ["", "## Observations (computed)", "",
          f"- Fine-tuned raw error is below the training-source constant in {nb}/10 folds and below zero-shot in {nz}/10.",
          f"- Fine-tuning collapses the spread of predictions (per-fold prediction SD 8.6-37.9° vs 23-59° zero-shot in "
          f"`summary.txt`) and reverses the within-microphone order: pair order accuracy falls from "
          f"{P['zero_all_order']:.2f} zero-shot ({P['zero_all_units_correct']}/10 folds > 0.5) to {P['ft_all_order']:.2f} "
          f"({P['ft_all_units_correct']}/10). The shuffled-metadata model is about as good in raw error (pooled "
          f"{P['shuffle_all_ang']:.1f}° vs {P['ft_all_ang']:.1f}°).",
          "- The pooled training-source constant is itself far from the oracle per-position constant "
          f"({P['train_const_all_ang']:.1f}° vs {P['oracle_group_all_ang']:.1f}°): the training sources' labels at a "
          "position are a poor guide to the held-out sources' angles there.",
          "- The oracle constants here come from `aggregate_r6.py` (per-RIR, per room×microphone). `summary.txt` reports "
          "an oracle per-group constant of 36.89° computed by the training script; the two use different pooling and "
          "this report uses the former throughout.", "",
          "## Reproduce", "",
          "```", "/storage/reie/.venv_custom_ssh/bin/python scripts/round2/r6_10fold_report.py", "```", "",
          f"Inputs: `{RUN}/r6_per_fold_metrics.csv` (from `aggregate_r6.py` in the same folder) and every fold's "
          f"`preds_*.csv`. Commit at generation: `{commit}`."]
    (OUT / "R6_10fold.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]))


if __name__ == "__main__":
    main()
