#!/usr/bin/env python3
"""R6 report (EXPERIMENTS_ROUND2.md R6 + the corrections at its end): twin-adapt phase 3, one source held out per fold.

Run: /storage/reie/experiments/twin-adapt/phase3-source-holdout-g{0,1}/fold_0<i>_S<k> (7 folds: S0, S1, S2, S3, S6, S7,
S8 held out in turn; heads-only fine-tuning of the locked model, 8 epochs, lr 1e-4, batch 8, seed 42, 8 train /
20 evaluation clips per RIR; all microphones of A0 + A1 in training, the held-out source only in evaluation).
Models (per-RIR median of the 20 clips):
  zero      the locked model                          r6-extra/<fold>/preds_zero_normal.csv (scripts/round2/r6_extra_eval.py)
  ft        after fine-tuning                         <fold>/preds_normal.csv
  shuffle   after FT, next-group permuted metadata    <fold>/preds_shuffle.csv
  arrayswap after FT, metadata swapped A0_Mk<->A1_M(k+5)   r6-extra/<fold>/preds_ft_arrayswap.csv
References:
  train_const  constant per room configuration x microphone fitted on the TRAINING sources' labels (MAE-minimising,
               1 deg / 0.25 m grid; the six other sources at that microphone)  <- the reference (planner correction)
  oracle_group / oracle_global  constants fitted on the held-out labels: ORACLES. With one held-out source per fold,
               the per-room x microphone oracle is the true value itself (up to the grid).
MAE per fold over the fold's held-out RIRs; pooled = mean over all held-out RIRs of all folds; with and without the S8
fold. Order accuracy / within-mic r need >= 2 held-out sources per position, so they exist only pooled over folds
(each RIR predicted by its own fold's model).
Writes reports/round2/R6.md and reports/round2/r6.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "distill"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/storage/reie/experiments/r1-dechorate-controls")
import compute_controls as cc  # noqa: E402
from big_metrics import order_and_within  # noqa: E402
from scripts.twin_adapt.eval_ckpt import load_preds  # noqa: E402

SRC = Path("/storage/reie/experiments/twin-adapt")
EXTRA = SRC / "r6-extra"
OUT = ROOT / "reports" / "round2"
MODELS = {"zero": lambda d: EXTRA / d.name / "preds_zero_normal.csv", "ft": lambda d: d / "preds_normal.csv",
          "shuffle": lambda d: d / "preds_shuffle.csv", "arrayswap": lambda d: EXTRA / d.name / "preds_ft_arrayswap.csv"}
NAMES = {"zero": "Before fine-tuning (locked)", "ft": "After fine-tuning", "shuffle": "After FT, permuted metadata (next group)",
         "arrayswap": "After FT, metadata swapped between arrays", "train_const": "Constant from training sources (room x mic)",
         "oracle_group": "[oracle] best constant on held-out labels (room x mic)",
         "oracle_global": "[oracle] best global constant on held-out labels"}


def const_points(test_keys, cat, train_srcs):
    by = defaultdict(list)
    for k in cat:
        if k[2] in train_srcs:
            by[(k[0], k[1])].append(k)
    pts = []
    for k in test_keys:
        ks = by[(k[0], k[1])]
        pa = cc.best_constant(np.array([cat[j]["angle_deg"] for j in ks]), cc.ANG_GRID)
        pr = cc.best_constant(np.array([cat[j]["radius_m"] for j in ks]), cc.RAD_GRID)
        ga, gr = cat[k]["angle_deg"], cat[k]["radius_m"]
        pts.append({"rir_path": cat[k]["rir_path"], "source": k[2], "gt_angle_deg": ga, "gt_radius_m": gr, "pred_angle_deg": pa,
                    "pred_radius_m": pr, "ang_err": abs(pa - ga), "fold_err": cc.fold_err(pa, ga), "rad_err": abs(pr - gr)})
    return pts


def mae(pts):
    if not pts:
        return None
    return {"n": len(pts), "ang": float(np.mean([p["ang_err"] for p in pts])), "fold": float(np.mean([p["fold_err"] for p in pts])),
            "rad": float(np.mean([p["rad_err"] for p in pts]))}


def f(x, d=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def cell(m):
    return "n/a" if m is None else f"{m['ang']:.1f} / {m['fold']:.1f} / {m['rad']:.2f}"


def main():
    cat = {k: v for k, v in cc.load_catalog().items() if v["array"] in ("A0", "A1")}
    folds = sorted((d for g in ("g0", "g1") for d in (SRC / f"phase3-source-holdout-{g}").glob("fold_0?_S?")
                    if (d / "summary.json").exists()), key=lambda p: p.name)
    sources = sorted({k[2] for k in cat})
    recs, pts_all, clip = [], defaultdict(list), defaultdict(list)
    for d in folds:
        s = json.loads((d / "summary.json").read_text())
        hold = s["hold"]
        test_keys = [k for k in cat if k[2] == hold]
        assert len(test_keys) == int(s["n_test_rirs"]), (d, len(test_keys), s["n_test_rirs"])
        ref = [cat[k]["rir_path"] for k in test_keys]
        rec = {"fold": d.name, "hold": hold, "n_train_rirs": int(s["n_train_rirs"]), "n_test_rirs": int(s["n_test_rirs"]),
               "ft_clip_ang_summary": s["ft_normal"].get("ang_mae") if isinstance(s.get("ft_normal"), dict) else None,
               "zero_clip_ang_summary": s["zero_normal"].get("ang_mae") if isinstance(s.get("zero_normal"), dict) else None}
        blocks = {}
        for k, fn in MODELS.items():
            p = fn(d)
            blocks[k] = cc.align_model_points(cc.per_rir_from_preds(p), ref) if p.exists() else None
            if p.exists():
                df = load_preds(p)
                df["fold_id"] = d.name
                clip[k].append(df)
        blocks["train_const"] = const_points(test_keys, cat, [x for x in sources if x != hold])
        og, oc = cc.oracle_heldout_preds(test_keys, cat)
        blocks["oracle_group"], blocks["oracle_global"] = og, oc
        for k, pts in blocks.items():
            rec[k] = mae(pts)
            if pts:
                pts_all[k].append((hold, pts))
        recs.append(rec)
    pooled = {}
    for s8 in ("all", "nos8"):
        for k in NAMES:
            pts = [p for hold, ps in pts_all.get(k, []) for p in ps if not (s8 == "nos8" and hold == "S8")]
            n_f = sum(1 for hold, _ in pts_all.get(k, []) if not (s8 == "nos8" and hold == "S8"))
            pooled[f"{k}_{s8}"] = {**(mae(pts) or {}), "n_folds": n_f} if pts else None
        for k in MODELS:
            if clip[k]:
                df = pd.concat(clip[k])
                if s8 == "nos8":
                    df = df[df.source != "S8"]
                pooled[f"{k}_{s8}_order"] = order_and_within(df)
    js = {"folds": recs, "pooled": pooled, "n_folds_done": len(folds)}
    (OUT / "r6.json").write_text(json.dumps(js, indent=1, default=float))

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    pa = lambda k, s="all": pooled.get(f"{k}_{s}")  # noqa: E731
    ft, tc, z = pa("ft"), pa("train_const"), pa("zero")
    beats = [r["hold"] for r in recs if r["ft"] and r["ft"]["ang"] < r["train_const"]["ang"]]
    better0 = [r["hold"] for r in recs if r["ft"] and r["zero"] and r["ft"]["ang"] < r["zero"]["ang"]]
    L = ["# R6. dEchorate source holdout, one source per fold (twin-adapt phase 3)", "",
         "Written by the worker from `scripts/round2/r6_report.py` (folds 0, 1 earlier on 48 GB GPUs; folds 2–6 by worker 4 on one RTX 6000 Ada, one after the other, same flags: `scripts/twin_adapt/run_phase3_r6_1gpu.sh`). Plan: `EXPERIMENTS_ROUND2.md`, R6, with the corrections at "
         "its end (training-source constant as the reference, the held-out-label constant only as an oracle, metadata swapped "
         "between arrays).", ""]
    if len(folds) < 7:
        L += [f"**Incomplete: {len(folds)} of 7 folds finished.**", ""]
    if ft and tc and z:
        L += ["## Verdict", "",
              f"- **Does fine-tuning beat the training-source constant on unseen sources?** "
              f"{'Yes' if ft['ang'] < tc['ang'] else 'No'}: pooled raw angle {ft['ang']:.1f}° after fine-tuning against "
              f"{tc['ang']:.1f}° for the constant ({len(beats)} of {len(recs)} folds below the constant"
              f"{': ' + ', '.join(beats) if beats else ''}). Without the S8 fold: {pa('ft','nos8')['ang']:.1f}° vs "
              f"{pa('train_const','nos8')['ang']:.1f}°.",
              f"- **Better or worse than before fine-tuning?** {'Better' if ft['ang'] < z['ang'] else 'Worse'}: "
              f"{ft['ang']:.1f}° after vs {z['ang']:.1f}° before (raw); folded {ft['fold']:.1f}° vs {z['fold']:.1f}°; "
              f"distance {ft['rad']:.2f} m vs {z['rad']:.2f} m ({len(better0)} of {len(recs)} folds improve in raw angle).", ""]
        o = {k: pooled.get(f"{k}_all_order") for k in MODELS}
        L += ["- **Ordering of unseen sources** (pooled over folds; pairs ≥ 10° apart at the same microphone): pair order "
              + "; ".join(f"{k} {o[k]['pair_order_acc']:.2f} (within-mic r {o[k]['within_mic_r']:+.2f})" for k in MODELS if o[k]) + ".",
              f"- **Metadata:** permuted (next group) {f(pa('shuffle')['ang'] if pa('shuffle') else None)}°, swapped between arrays "
              f"{f(pa('arrayswap')['ang'] if pa('arrayswap') else None)}°, against {ft['ang']:.1f}° with the true metadata.", ""]
    L += ["## Setup", "",
          "- Locked model `free-mic-z-h100-miczfree-s2033/ckpt/best.tar` (epoch 40); heads-only fine-tuning per fold, 8 epochs, "
          "lr 1e-4, batch 8, seed 42, 8 training clips per RIR; dEchorate A0 + A1 (`/storage/reie/data/dechorate-arr01`, 11 room "
          "configurations × 10 microphones × 7 sources = 748 RIRs after the radius filter).",
          "- Evaluation: 20 clips per RIR, seed 42, SNR 20 dB, no evaluation noise, validation speech list "
          "`config/reie_validation_speech_local.txt`. Cells: raw angle ° / mirror-folded angle ° / distance m, MAE of the "
          "per-RIR median prediction.",
          "- Zero-shot per-RIR predictions and the array swap were scored after the runs by `scripts/round2/r6_extra_eval.py` "
          "(the fold run stores only the zero-shot metrics; `zero_clip_ang_summary` below checks them).",
          "- With one held-out source per fold, the oracle constant per room × microphone equals the true value up to "
          "its 1° / 0.25 m grid; it is listed only for completeness.", "",
          "## Per fold", "",
          "| fold | held out | train / test RIRs | " + " | ".join(NAMES[k] for k in NAMES) + " |",
          "|---|---|---|" + "---|" * len(NAMES)]
    for r in recs:
        L.append(f"| {r['fold']} | {r['hold']} | {r['n_train_rirs']} / {r['n_test_rirs']} | " + " | ".join(cell(r.get(k)) for k in NAMES) + " |")
    L += ["", "## Pooled (mean over held-out RIRs)", "", "| Method | all folds | without the S8 fold |", "|---|---|---|"]
    for k in NAMES:
        L.append(f"| {NAMES[k]} | {cell(pa(k))} | {cell(pa(k, 'nos8'))} |")
    L += ["", "| Model | pair order (all) | within-mic r (all) | pairs | pair order (no S8) | within-mic r (no S8) |", "|---|---|---|---|---|---|"]
    for k in MODELS:
        a, b = pooled.get(f"{k}_all_order"), pooled.get(f"{k}_nos8_order")
        if a:
            L.append(f"| {NAMES[k]} | {a['pair_order_acc']:.2f} | {a['within_mic_r']:+.2f} | {a['n_pairs_compared']} | "
                     f"{b['pair_order_acc']:.2f} | {b['within_mic_r']:+.2f} |")
    L += ["", "Check of the zero-shot re-scoring (clip-level angle MAE stored by the fold run): "
          + "; ".join(f"{r['hold']} {f(r['zero_clip_ang_summary'], 2)}°" for r in recs) + ".", "",
          "## Difference from `R6_10fold.md`", "",
          "`R6_10fold.md` reports the earlier run `r6-dechorate-source-holdout-s2033`: ten folds, each holding out **two** of the "
          "seven sources (five training sources per fold), the same heads-only recipe. This report is the planner's R6: seven "
          "folds holding out **one** source each (six training sources), i.e. twin-adapt phase 3. Both use the training-source "
          "constant as the reference; this one adds the array swap.", "",
          f"Folds: `{SRC}/phase3-source-holdout-g0` (folds 0, 2, 4, 6) and `-g1` (1, 3, 5); W&B group `r6-phase3`. "
          f"Commit at generation: `{commit}`."]
    (OUT / "R6.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
