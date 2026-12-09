#!/usr/bin/env python3
"""D-big / L-big data (reports/distill-big/EXPERIMENTS_DISTILL_BIG.md, section 1).

Training groups (pairs that passed the 2 ms alignment check):
  G1  dechorate-arr01, array A1 only, sources S0, S1, S2, S6   (then the teacher-error filter, see `filter`)
  G2  dechorate-arrX, arrays A2-A5, sources S0, S1, S2, S6
  G3  but-all, rooms VUT_FIT_C236, VUT_FIT_L207, VUT_FIT_L212, VUT_FIT_Q301, all sources
Dropped: sources behind the microphone in the rotated frame (source_y < mic_y of the rotated metadata).
Never in training (asserted): array A0, sources S3, S7, S8.
Labels: angle/radius of the rotated metadata (scripts/eval_but.load_rotated_but_entries), as for evaluation.

Commands:
  candidates   write <EXP>/pairs_candidates.csv (all three groups before the teacher-error filter) and the
               evaluation trees (twin = rir_target written as wav; measured = links to the original trees)
  filter       read the locked model's predictions on the G1 candidates' twin, drop G1 pairs whose per-RIR median
               prediction is more than 20 deg from the true angle; write <EXP>/pairs_train.csv and counts
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT  # noqa: E402

sys.path.insert(0, str(PROJECT))
EXP = Path("/storage/reie/experiments/distill-big")
PAIRS = Path("/storage/reie/data/twin-adapt-pairs")
TREES = Path("/storage/reie/data/distill-big-eval")
ROOTS = {"dechorate-arr01": Path("/storage/reie/data/dechorate-arr01"),
         "dechorate-arrX": Path("/storage/reie/data/dechorate-arrX"),
         "but-all": Path("/storage/reie/data/but-all")}
TRAIN_SRC = ("S0", "S1", "S2", "S6")
BUT_ROOMS = ("VUT_FIT_C236", "VUT_FIT_L207", "VUT_FIT_L212", "VUT_FIT_Q301")
TEST_SETS = {"T1": ("A1", ("S3", "S7")), "T2": ("A0", TRAIN_SRC), "T3": ("A0", ("S3", "S7"))}


def _entries(tree):
    from scripts.eval_but import load_rotated_but_entries
    return {os.path.normpath(e["rir_path"]): e for e in load_rotated_but_entries(ROOTS[tree])}


def _table(tree):
    idx = pd.read_csv(PAIRS / tree / "index.csv")
    idx = idx[~idx.excluded].copy()
    ents = _entries(tree)
    idx["meas_wav"] = idx.meas_wav.map(os.path.normpath)
    e = idx.meas_wav.map(ents)
    assert e.notna().all(), f"{tree}: pair without rotated entry"
    idx["angle_deg"] = [float(x["angle_deg"]) for x in e]
    idx["radius_m"] = [float(x["radius_m"]) for x in e]
    idx["behind"] = [float(x["source_y"]) < float(x["mic_y"]) for x in e]
    idx["array"] = idx.mic.str.split("_").str[0]
    idx["tree"] = tree
    return idx


def candidates():
    EXP.mkdir(parents=True, exist_ok=True)
    a01, ax, but = _table("dechorate-arr01"), _table("dechorate-arrX"), _table("but-all")
    g1 = a01[(a01.array == "A1") & a01.source.isin(TRAIN_SRC)].assign(group="G1")
    g2 = ax[ax.array.isin(["A2", "A3", "A4", "A5"]) & ax.source.isin(TRAIN_SRC)].assign(group="G2")
    g3 = but[but.room.isin(BUT_ROOMS)].assign(group="G3")
    allc = pd.concat([g1, g2, g3], ignore_index=True)
    counts = {"before_behind_filter": allc.group.value_counts().sort_index().to_dict(),
              "behind_dropped": allc[allc.behind].group.value_counts().sort_index().to_dict()}
    allc = allc[~allc.behind]
    assert not ((allc.tree == "dechorate-arr01") & (allc.array == "A0")).any()
    assert not allc[allc.tree != "but-all"].source.isin(["S3", "S7", "S8"]).any()
    counts["after_behind_filter"] = allc.group.value_counts().sort_index().to_dict()
    allc.to_csv(EXP / "pairs_candidates.csv", index=False)

    # test pairs (aligned) for the twin trees; measured trees use all RIRs
    tests = []
    for t, (arr, srcs) in TEST_SETS.items():
        tests.append(a01[(a01.array == arr) & a01.source.isin(srcs)].assign(test=t))
    tests = pd.concat(tests, ignore_index=True)
    tests.to_csv(EXP / "pairs_test_aligned.csv", index=False)
    counts["test_aligned_pairs"] = tests.test.value_counts().sort_index().to_dict()
    (EXP / "counts_candidates.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))

    _target_tree("target_T", tests)                                     # twin of T1-T3 (aligned)
    _target_tree("target_G1cand", allc[allc.group == "G1"])             # twin of the G1 candidates
    _link_tree("meas_arr01_noS8", ROOTS["dechorate-arr01"], lambda p: p[-1] != "S8")   # T1-T3 + G1, measured
    for g in ("G2", "G3"):  # measured training pairs (memorisation check), all candidates of the group
        rels = set(allc[allc.group == g].rel)
        tree = allc[allc.group == g].tree.iloc[0]
        _link_tree(f"meas_{g}", ROOTS[tree], lambda p, rels=rels: "/".join(p) in rels)


def _target_tree(name, tab):
    out = TREES / name
    if (out / "_complete").exists():
        return
    for r in tab.itertuples():
        d = out / r.rel
        (d / "RIR").mkdir(parents=True, exist_ok=True)
        meta = ROOTS[r.tree] / r.rel / "rotated_metadata.json"
        if not (d / "rotated_metadata.json").exists():
            os.symlink(meta.resolve(), d / "rotated_metadata.json")
        z = np.load(r.twin_path)
        sf.write(d / "RIR" / "rir_target.wav", z["rir_target"][0, 0].astype(np.float32), int(z["fs"]), subtype="FLOAT")
    (out / "_complete").write_text(str(len(tab)))
    print(name, len(tab))


def _link_tree(name, root, keep):
    out = TREES / name
    if (out / "_complete").exists():
        return
    n = 0
    for mp in sorted(root.rglob("rotated_metadata.json")):
        rel = mp.parent.relative_to(root)
        if not keep(rel.parts):
            continue
        d = out / rel
        d.mkdir(parents=True, exist_ok=True)
        for f in ("rotated_metadata.json", "RIR"):
            if not (d / f).exists():
                os.symlink((mp.parent / f).resolve(), d / f)
        n += 1
    assert n > 0, name
    (out / "_complete").write_text(str(n))
    print(name, n)


def filter_g1(preds_csv=EXP / "preflight/locked_on_target_G1cand/per_entry_preds.csv", thr=20.0):
    c = pd.read_csv(EXP / "pairs_candidates.csv")
    p = pd.read_csv(preds_csv)
    p["rel"] = p.rir_path.map(lambda s: "/".join(Path(s).parts[-5:-2]))
    med = p.groupby("rel").agg(pred=("pred_angle_deg", "median"), gt=("gt_angle_deg", "first"))
    g1 = c[c.group == "G1"].join(med, on="rel")
    assert g1["pred"].notna().all()
    g1["teacher_err"] = (g1["pred"] - g1["gt"]).abs()  # not g1.gt: that is DataFrame.gt (greater-than)
    drop = g1[g1.teacher_err > thr]
    keep = pd.concat([g1[g1.teacher_err <= thr].drop(columns=["pred", "gt"]), c[c.group != "G1"]], ignore_index=True)
    keep.to_csv(EXP / "pairs_train.csv", index=False)
    counts = json.loads((EXP / "counts_candidates.json").read_text())
    counts["teacher_filter_G1"] = {"threshold_deg": thr, "dropped_total": int(len(drop)),
                                   "dropped_by_source": drop.source.value_counts().sort_index().to_dict(),
                                   "candidates_by_source": g1.source.value_counts().sort_index().to_dict(),
                                   "median_teacher_err_by_source": g1.groupby("source").teacher_err.median().round(2).to_dict()}
    counts["final_train_pairs"] = keep.group.value_counts().sort_index().to_dict()
    counts["final_train_pairs_by_group_source"] = {g: v.source.value_counts().sort_index().to_dict()
                                                   for g, v in keep.groupby("group")}
    (EXP / "counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))
    return keep


if __name__ == "__main__":
    {"candidates": candidates, "filter": filter_g1}[sys.argv[1]]()
