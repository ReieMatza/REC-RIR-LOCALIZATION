"""Metrics for the distillation pilot, from eval_but per_entry_preds.csv files.

Reuses scripts/twin_adapt/eval_ckpt.py's block() (clip-level raw/folded/distance MAE; edge fraction and
correlations from per-RIR medians; oracle per-microphone constant) and adds:
- the training-source constant on S0, S1, S2, S6 (no S8) and, for continuity, with S8;
- the within-microphone statistics of criterion 1 (reports/distill/EXPERIMENTS_DISTILL.md, verdict section):
    d = median predicted angle of S7 - median predicted angle of S3 at a microphone position (room configuration
        x microphone); sign accuracy = share of positions with d > 0 (true d > 0 everywhere; d <= 0 is wrong);
    within-microphone r = correlation over RIRs of the per-RIR median prediction with the true angle, after
        subtracting at each position the mean of its RIRs' medians and of their true angles (ANSWERS.md 9);
        the clip-level version is reported as within_mic_r_clip (not a gate).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HELDOUT, PROJECT, TRAIN_SOURCES, pair_table  # noqa: E402

sys.path.insert(0, str(PROJECT))
from scripts.twin_adapt.eval_ckpt import block, load_preds, trainsrc_constant  # noqa: E402


def within_mic(df: pd.DataFrame) -> dict:
    """Criterion 1 statistics (ANSWERS.md 1 and 9). Positions = room configuration x microphone with both S3 and
    S7. d = median prediction(S7) - median prediction(S3). within_mic_r (gate) = correlation over RIRs between the
    per-RIR median prediction and the true angle, after subtracting at each position the mean of its RIRs' medians
    and of their true angles. within_mic_r_clip = the same over clips (not a gate)."""
    df = df[df.source.isin(HELDOUT)].assign(_pos=lambda x: x.room + "/" + x.mic)
    g = df.groupby("rir_path").agg(p=("pred_angle_deg", "median"), t=("gt_angle_deg", "first"),
                                   pos=("_pos", "first"), src=("source", "first"))
    med = g.pivot_table(index="pos", columns="src", values="p")
    tru = g.pivot_table(index="pos", columns="src", values="t")
    both = med.dropna(subset=list(HELDOUT)).index
    d = med.loc[both, "S7"] - med.loc[both, "S3"]
    dt = tru.loc[both, "S7"] - tru.loc[both, "S3"]
    assert (dt > 0).all(), "true d is not positive everywhere"

    def r_centered(p, t, pos):
        pc = p - p.groupby(pos).transform("mean")
        tc = t - t.groupby(pos).transform("mean")
        return float(np.corrcoef(pc, tc)[0, 1]) if pc.std() > 1e-12 else float("nan")

    gb = g[g.pos.isin(both)]
    cb = df[df._pos.isin(both)]
    arr = pd.Series([b.split("/")[1][:2] for b in both], index=both)
    return {"n_positions": int(len(both)), "sign_acc": float((d > 0).mean()),
            "within_mic_r": r_centered(gb.p, gb.t, gb.pos),
            "within_mic_r_clip": r_centered(cb.pred_angle_deg, cb.gt_angle_deg, cb._pos),
            "mean_d_A0": float(d[arr == "A0"].mean()), "mean_d_A1": float(d[arr == "A1"].mean()),
            "true_d_A0": float(dt[arr == "A0"].mean()), "true_d_A1": float(dt[arr == "A1"].mean())}


_ALIGNED = None


def aligned_mask(df: pd.DataFrame) -> pd.Series:
    """True for clips of RIRs whose pair passed the 2 ms alignment check (the 191 S3 + S7 pairs)."""
    global _ALIGNED
    if _ALIGNED is None:
        _ALIGNED = set(pair_table(HELDOUT).rel)
    rel = df.room + "/" + df.mic + "/" + df.source
    return rel.isin(_ALIGNED)


def heldout_metrics(csv: Path) -> dict:
    """Evaluation-1 block for one per_entry_preds.csv of S3 + S7: all 220 RIRs and the 191 aligned pairs."""
    df = load_preds(csv)
    df = df[df.source.isin(HELDOUT)]
    out = {}
    for name, sub in (("all", df), ("aligned", df[aligned_mask(df)])):
        b = block(sub, TRAIN_SOURCES)
        g = sub.groupby("rir_path").agg(ga=("gt_angle_deg", "first"), room=("room", "first"), mic=("mic", "first"),
                                        gr=("gt_radius_m", "first"))
        with8 = trainsrc_constant(g, TRAIN_SOURCES + ("S8",))
        b.update({f"{k}_withS8": v for k, v in with8.items()})
        b.update(within_mic(sub))
        b["by_source"] = {s: block(v) for s, v in sub.groupby("source")}
        b["by_array"] = {a: block(v) for a, v in sub.groupby("array")}
        out[name] = b
    return out


def plain_metrics(csv: Path, train_sources=None) -> dict:
    df = load_preds(csv)
    out = {"all": block(df, train_sources)}
    out["by_source"] = {s: block(v) for s, v in df.groupby("source")}
    out["by_array"] = {a: block(v) for a, v in df.groupby("array")}
    return out
