#!/usr/bin/env python3
"""Distill-CV data (reports/distill-cv/EXPERIMENTS_DISTILL_CV.md, section 1).

Near-wall arrays A0/A1 only (dechorate-arr01 pair files, aligned pairs), sources S0, S1, S2, S3, S6, S7; S8 excluded.

Commands:
  trees    evaluation trees under /storage/reie/data/distill-cv-eval:
             twin_all          rir_target (twin) of every aligned A0/A1 pair without S8 (teacher filter + ceiling)
             f<k>/heldout      measured A0/A1 RIRs of fold k's two held-out sources (all, not only aligned)
             f<k>/train        measured A0/A1 RIRs of fold k's training sources (memorisation check)
           (needs folds.json for the per-fold trees; run `folds` first)
  folds    choose the six folds (labels only) and write reports/distill-cv/folds.json
  filter   teacher-error filter from the locked model's predictions on twin_all: per fold, the training pairs
           (other four sources, A0 and A1, aligned) whose per-RIR median prediction is within 20 deg of the true
           angle -> <EXP>/f<k>/pairs_train.csv; counts per fold and source -> <EXP>/counts.json and folds.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MEAS_ROOT, PROJECT, pair_table  # noqa: E402

EXP = Path("/storage/reie/experiments/distill-cv")
TREES = Path("/storage/reie/data/distill-cv-eval")
FOLDS_JSON = PROJECT / "reports/distill-cv/folds.json"
SOURCES = ("S0", "S1", "S2", "S3", "S6", "S7")
ARRAYS = ("A0", "A1")
MIN_DIFF = 10.0
TEACHER_THR = 20.0
TWIN_PREDS = EXP / "teacher_twin_all" / "per_entry_preds.csv"


def all_pairs() -> pd.DataFrame:
    p = pair_table(SOURCES)
    p["array"] = p.mic.str.split("_").str[0]
    assert set(p.array) == set(ARRAYS) and not p.source.isin(["S8"]).any()
    return p


def folds():
    """15 source pairs in lexicographic order; valid if, on both arrays, the median over positions (room x mic)
    of |true angle difference| is >= 10 deg; the first 6-subset (lexicographic over the valid pairs) in which
    every source is held out exactly twice; if none, the first 6-subset with the most even counts."""
    p = all_pairs()
    lab = p.groupby(["array", "room", "mic", "source"]).angle_deg.first()
    cand = []
    for a, b in itertools.combinations(SOURCES, 2):
        med = {}
        for arr in ARRAYS:
            la, lb = lab.loc[arr].xs(a, level="source"), lab.loc[arr].xs(b, level="source")
            d = (la - lb).abs().dropna()
            med[arr] = float(d.median())
        cand.append({"pair": [a, b], "median_abs_diff_deg": med, "valid": all(v >= MIN_DIFF for v in med.values())})
    valid = [tuple(c["pair"]) for c in cand if c["valid"]]
    chosen, how = None, "exact"
    for combo in itertools.combinations(valid, 6):
        cnt = Counter(s for pr in combo for s in pr)
        if all(cnt[s] == 2 for s in SOURCES):
            chosen = combo
            break
    if chosen is None:
        how = "most even"
        best = None
        for combo in itertools.combinations(valid, 6):
            cnt = Counter(s for pr in combo for s in pr)
            spread = max(cnt[s] for s in SOURCES) - min(cnt[s] for s in SOURCES)
            if best is None or spread < best[0]:
                best = (spread, combo)
        chosen = best[1]
    out = {"sources": list(SOURCES), "arrays": list(ARRAYS), "min_median_abs_diff_deg": MIN_DIFF,
           "candidates": cand, "selection": how,
           "folds": [{"fold": k + 1, "heldout": list(pr), "train": [s for s in SOURCES if s not in pr]}
                     for k, pr in enumerate(chosen)]}
    FOLDS_JSON.parent.mkdir(parents=True, exist_ok=True)
    FOLDS_JSON.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def load_folds():
    return json.loads(FOLDS_JSON.read_text())["folds"]


def _link_tree(out: Path, keep):
    if (out / "_complete").exists():
        return
    n = 0
    for mp in sorted(MEAS_ROOT.rglob("rotated_metadata.json")):
        rel = mp.parent.relative_to(MEAS_ROOT)
        room, mic, src = rel.parts[-3:]
        if not keep(mic.split("_")[0], src):
            continue
        d = out / rel
        d.mkdir(parents=True, exist_ok=True)
        for f in ("rotated_metadata.json", "RIR"):
            if not (d / f).exists():
                os.symlink((mp.parent / f).resolve(), d / f)
        n += 1
    assert n > 0, out
    (out / "_complete").write_text(str(n))
    print(out, n)


def _target_tree(out: Path, tab: pd.DataFrame):
    if (out / "_complete").exists():
        return
    for r in tab.itertuples():
        d = out / r.rel
        (d / "RIR").mkdir(parents=True, exist_ok=True)
        if not (d / "rotated_metadata.json").exists():
            os.symlink((MEAS_ROOT / r.rel / "rotated_metadata.json").resolve(), d / "rotated_metadata.json")
        z = np.load(r.twin_path)
        sf.write(d / "RIR" / "rir_target.wav", z["rir_target"][0, 0].astype(np.float32), int(z["fs"]), subtype="FLOAT")
    (out / "_complete").write_text(str(len(tab)))
    print(out, len(tab))


def trees():
    _target_tree(TREES / "twin_all", all_pairs())
    if FOLDS_JSON.exists():
        for f in load_folds():
            k, ho, tr = f["fold"], set(f["heldout"]), set(f["train"])
            _link_tree(TREES / f"f{k}" / "heldout", lambda arr, s, ho=ho: arr in ARRAYS and s in ho)
            _link_tree(TREES / f"f{k}" / "train", lambda arr, s, tr=tr: arr in ARRAYS and s in tr)


def teacher_medians() -> pd.Series:
    p = pd.read_csv(TWIN_PREDS)
    p["rel"] = p.rir_path.map(lambda s: "/".join(Path(s).parts[-5:-2]))
    return p.groupby("rel").pred_angle_deg.median()


def filter_folds():
    p = all_pairs()
    med = teacher_medians()
    assert p.rel.isin(med.index).all(), "teacher prediction missing for some aligned pair"
    p["teacher_pred"] = p.rel.map(med)
    p["teacher_err"] = (p["teacher_pred"] - p["angle_deg"]).abs()
    fj = json.loads(FOLDS_JSON.read_text())
    counts = {"threshold_deg": TEACHER_THR,
              "aligned_pairs_by_source_array": {f"{s}_{a}": int(n) for (s, a), n in p.groupby(["source", "array"]).size().items()},
              "teacher_median_err_by_source_array": {f"{s}_{a}": round(float(v), 2) for (s, a), v in
                                                     p.groupby(["source", "array"]).teacher_err.median().items()},
              "folds": {}}
    for f in fj["folds"]:
        k = f["fold"]
        c = p[p.source.isin(f["train"])]
        keep = c[c.teacher_err <= TEACHER_THR].drop(columns=["teacher_pred"])
        drop = c[c.teacher_err > TEACHER_THR]
        assert not keep.source.isin(f["heldout"] + ["S8"]).any()
        (EXP / f"f{k}").mkdir(parents=True, exist_ok=True)
        keep.to_csv(EXP / f"f{k}" / "pairs_train.csv", index=False)
        cf = {"candidates": int(len(c)), "kept": int(len(keep)), "dropped": int(len(drop)),
              "kept_by_source_array": {f"{s}_{a}": int(n) for (s, a), n in keep.groupby(["source", "array"]).size().items()},
              "dropped_by_source_array": {f"{s}_{a}": int(n) for (s, a), n in drop.groupby(["source", "array"]).size().items()}}
        counts["folds"][str(k)] = cf
        f["train_pairs"] = {"kept": cf["kept"], "dropped": cf["dropped"], "kept_by_source_array": cf["kept_by_source_array"]}
    (EXP / "counts.json").write_text(json.dumps(counts, indent=1))
    FOLDS_JSON.write_text(json.dumps(fj, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    {"folds": folds, "trees": trees, "filter": filter_folds}[sys.argv[1]]()
