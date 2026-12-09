"""D-big metrics (EXPERIMENTS_DISTILL_BIG.md section 5) from eval_but per_entry_preds.csv files.

Test sets (dEchorate A0/A1): T1 = A1 x S3, S7; T2 = A0 x S0, S1, S2, S6; T3 = A0 x S3, S7.
- block(): clip-level raw / folded / distance MAE, per-RIR-median raw MAE, edge fraction and r(angle), r(distance)
  on per-RIR medians (scripts/twin_adapt/eval_ckpt.block).
- pairwise order accuracy: at each position (room configuration x microphone), for every pair of test sources whose
  true angles differ by >= 10 deg, whether the per-RIR median predictions are in the same order as the true angles
  (equal predictions count as wrong); share of correct pairs over all positions.
- within-microphone r: per-RIR medians, centred per position (positions with >= 2 test sources); clip-level too.
- references: global constant (median angle and distance of all G1 training pairs); for T1 the training-source
  constant per A1 position (median of the G1 training labels at that position); oracle constant per position.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT  # noqa: E402

sys.path.insert(0, str(PROJECT))
from scripts.twin_adapt.eval_ckpt import block, fold_err, load_preds  # noqa: E402

EXP = Path("/storage/reie/experiments/distill-big")
TEST_SETS = {"T1": ("A1", ("S3", "S7")), "T2": ("A0", ("S0", "S1", "S2", "S6")), "T3": ("A0", ("S3", "S7"))}


def subset(df, name):
    arr, srcs = TEST_SETS[name]
    return df[(df.array == arr) & df.source.isin(srcs)]


def _rir(df):
    g = df.groupby("rir_path").agg(p=("pred_angle_deg", "median"), t=("gt_angle_deg", "first"),
                                   pr=("pred_radius_m", "median"), tr=("gt_radius_m", "first"),
                                   room=("room", "first"), mic=("mic", "first"), src=("source", "first"))
    g["pos"] = g.room + "/" + g.mic
    return g


def order_and_within(df):
    g = _rir(df)
    ok, n = 0, 0
    for _, v in g.groupby("pos"):
        for (_, a), (_, b) in itertools.combinations(v.iterrows(), 2):
            if abs(a.t - b.t) < 10:
                continue
            n += 1
            ok += int((a.p - b.p) * (a.t - b.t) > 0)
    multi = g.groupby("pos").src.transform("nunique") >= 2
    gm = g[multi]

    def rc(p, t, pos):
        pc, tc = p - p.groupby(pos).transform("mean"), t - t.groupby(pos).transform("mean")
        return float(np.corrcoef(pc, tc)[0, 1]) if len(pc) > 2 and pc.std() > 1e-12 else float("nan")

    pos_c = df.room + "/" + df.mic
    keep = pos_c.isin(set(gm.pos))
    return {"pair_order_acc": ok / n if n else float("nan"), "n_pairs_compared": n,
            "n_positions": int(gm.pos.nunique()), "within_mic_r": rc(gm.p, gm.t, gm.pos),
            "within_mic_r_clip": rc(df.pred_angle_deg[keep], df.gt_angle_deg[keep], pos_c[keep])}


_G1 = None


def g1_labels():
    global _G1
    if _G1 is None:
        t = pd.read_csv(EXP / "pairs_train.csv")
        _G1 = t[t.group == "G1"]
    return _G1


def references(df, name):
    g = _rir(df)
    g1 = g1_labels()
    ga, gr = float(g1.angle_deg.median()), float(g1.radius_m.median())
    out = {"global_const_angle": ga, "global_const_dist": gr,
           "global_const_raw": float((g.t - ga).abs().mean()), "global_const_fold": float(fold_err(np.full(len(g), ga), g.t.values).mean()),
           "global_const_dist_mae": float((g.tr - gr).abs().mean())}
    oa = g.groupby("pos").t.transform("median")
    out["oracle_const_raw"] = float((g.t - oa).abs().mean())
    if name == "T1":
        g1 = g1.assign(pos=g1.room + "/" + g1.mic)
        c = g1.groupby("pos").agg(ca=("angle_deg", "median"), cr=("radius_m", "median"))
        m = g.join(c, on="pos")
        okm = m.ca.notna()
        out.update(trainsrc_const_raw=float((m.ca[okm] - m.t[okm]).abs().mean()),
                   trainsrc_const_dist=float((m.cr[okm] - m.tr[okm]).abs().mean()),
                   trainsrc_const_n_rirs=int(okm.sum()))
    return out


def set_metrics(df, name, refs=True):
    s = subset(df, name)
    if len(s) == 0:
        return {"n_rirs": 0}
    b = block(s)
    b = {k: v for k, v in b.items() if not k.startswith("const_")}
    b.update(order_and_within(s))
    b["by_source"] = {k: block(v) for k, v in s.groupby("source")}
    if refs:
        b.update(references(s, name))
    return b


def test_metrics(csv: Path, refs=True) -> dict:
    df = load_preds(csv)
    return {t: set_metrics(df, t, refs) for t in TEST_SETS}


def group_metrics(csv: Path) -> dict:
    df = load_preds(csv)
    b = block(df)
    return {k: v for k, v in b.items() if not k.startswith("const_")}
