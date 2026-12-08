#!/usr/bin/env python3
"""Label-only checks behind reports/distill/QUESTIONS.md (no model, no GPU).

Inputs: the twin-adapt pair index (A0/A1) and the rotated dEchorate entries / step-0 predictions written by the
twin-adapt pilot evaluation of the locked model (eval_but, standard dEchorate protocol).
"""
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = Path("/storage/reie/data/twin-adapt-pairs/dechorate-arr01/index.csv")
EV = Path("/storage/reie/experiments/twin-adapt/pilot-step0/evals/dechorate_all_normal")
TRAIN, HELD = ["S0", "S1", "S2", "S6"], ["S3", "S7"]

idx = pd.read_csv(PAIRS).rename(columns={"meas_wav": "rir_path"})
r = pd.read_csv(EV / "rotated_entries.csv").merge(idx[["rir_path", "excluded", "twin_gain"]], on="rir_path")
r["arr"] = r.mic_id.str[:2]
ok = r[~r.excluded]

print("== pairs passing the 2 ms check, per source ==")
print(ok.groupby("spk_setup").size().to_string())

print("\n== true angle per source and array (aligned pairs) ==")
print(ok.groupby(["spk_setup", "arr"]).angle_deg.agg(["size", "median", "min", "max"]).round(1).to_string())


def const_ref(sources, held):
    c = r[r.spk_setup.isin(sources)].groupby("group_key")[["angle_deg", "radius_m"]].median()
    h = held.join(c, on="group_key", rsuffix="_c")
    return ((h.angle_deg - h.angle_deg_c).abs().mean(), (h.radius_m - h.radius_m_c).abs().mean(),
            np.corrcoef(h.angle_deg, h.angle_deg_c)[0, 1], len(h))


print("\n== training-source constant on held-out S3+S7 (per room config and microphone; median of labels) ==")
for subset, held in [("all 220 measured RIRs", r[r.spk_setup.isin(HELD)]),
                     ("191 aligned pairs", ok[ok.spk_setup.isin(HELD)])]:
    for name, src in [("S0,S1,S2,S6", TRAIN), ("S0,S1,S2,S6,S8", TRAIN + ["S8"])]:
        mae, dmae, rr, n = const_ref(src, held)
        print(f"{subset:22s} fit on {name:15s} n={n}: raw {mae:.2f} deg, dist {dmae:.3f} m, r(angle) {rr:.3f}")

h = r[r.spk_setup.isin(HELD)].copy()
h["arr_mean"] = h.groupby("arr").angle_deg.transform("mean")
print(f"\nr(per-array mean of held-out labels, true), n={len(h)}: {np.corrcoef(h.arr_mean, h.angle_deg)[0, 1]:.3f}")
print("held-out cluster means:")
print(h.groupby(["arr", "spk_setup"]).angle_deg.mean().round(1).to_string())

print("\n== eval_but film_mode='shuffle' donors (next group_key in sorted order) ==")
g = r.groupby("group_key")[["rt60", "mic_x", "mic_y", "mic_z"]].first()
keys = sorted(g.index)
donor = {k: keys[(i + 1) % len(keys)] for i, k in enumerate(keys)}
same = np.array([k.split("/")[1][:2] == donor[k].split("/")[1][:2] for k in keys])
same_room = np.array([k.split("/")[0] == donor[k].split("/")[0] for k in keys])
dmic = np.array([100 * np.linalg.norm(g.loc[donor[k], ["mic_x", "mic_y", "mic_z"]] - g.loc[k, ["mic_x", "mic_y", "mic_z"]])
                 for k in keys])
print(f"{len(keys)} microphone positions; donor in same array {same.mean():.2f}, same room {same_room.mean():.2f}")
print(f"donor displacement same array: {dmic[same].min():.1f}-{dmic[same].max():.1f} cm (median {np.median(dmic[same]):.1f}); "
      f"other array: {dmic[~same].min():.1f}-{dmic[~same].max():.1f} cm")

print("\n== polarity of the measured direct peak vs locked-model edge fraction (all 748 RIRs, 20 clips each) ==")
p = pd.read_csv(EV / "per_entry_preds.csv").merge(idx[["rir_path", "twin_gain"]], on="rir_path")
p["edge"] = (p.pred_angle_deg <= 10) | (p.pred_angle_deg >= 170)
print("pairs with negative direct peak (twin_gain<0):", int((idx[~idx.excluded].twin_gain < 0).sum()), "of", int((~idx.excluded).sum()))
print(p.groupby(p.twin_gain < 0).agg(edge=("edge", "mean"), raw_mae=("angle_error_deg", "mean"), clips=("edge", "size")).round(2).to_string())

print("\n== candidate within-microphone criterion on held-out S3+S7 (existing pilot predictions, 220 RIRs x 20 clips) ==")
print("per (room config, microphone): d = median pred(S7) - median pred(S3); true d = label(S7) - label(S3)")
EVS = {
    "locked step 0": EV.parent / "dechorate_heldout_normal",
    "P-twin epoch8": Path("/storage/reie/experiments/twin-adapt/pilot-twin/evals/epoch8/dechorate_heldout_normal"),
    "P-meas epoch8": Path("/storage/reie/experiments/twin-adapt/pilot-meas/evals/epoch8/dechorate_heldout_normal"),
}
lab = r[["rir_path", "spk_setup", "arr"]]
for name, d in EVS.items():
    q = pd.read_csv(d / "per_entry_preds.csv").merge(lab, on="rir_path")
    per = q.groupby(["group_key", "arr", "spk_setup"]).agg(pred=("pred_angle_deg", "median"), true=("gt_angle_deg", "first")).reset_index()
    w = per.pivot_table(index=["group_key", "arr"], columns="spk_setup", values=["pred", "true"]).dropna()
    dp = w[("pred", "S7")] - w[("pred", "S3")]
    dt = w[("true", "S7")] - w[("true", "S3")]
    arr = w.index.get_level_values("arr")
    q["pc"] = q.pred_angle_deg - q.groupby("group_key").pred_angle_deg.transform("mean")
    q["tc"] = q.gt_angle_deg - q.groupby("group_key").gt_angle_deg.transform("mean")
    rw = np.corrcoef(q.pc, q.tc)[0, 1]
    print(f"{name:14s} n_mic={len(w)}: sign correct {np.mean(np.sign(dp) == np.sign(dt)):.2f}; "
          f"mean d A0 {dp[arr == 'A0'].mean():+.1f} (true {dt[arr == 'A0'].mean():+.1f}), "
          f"A1 {dp[arr == 'A1'].mean():+.1f} (true {dt[arr == 'A1'].mean():+.1f}); within-mic r {rw:+.3f}")
print("training-source constant: d = 0 at every microphone by construction; within-mic r undefined (constant)")
