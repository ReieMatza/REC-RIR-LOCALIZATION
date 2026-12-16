#!/usr/bin/env python3
"""ID-distill stage 1.4 tables -> reports/id-distill/stage1/zeroshot.md (from zeroshot.py metrics' inputs)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zeroshot import block, load, selected  # noqa: E402

sel = selected()
P = {k: pd.concat([load(ds, k, sel) for ds in ("dEchorate", "BUT")], ignore_index=True) for k in ("twin", "meas")}
tp = pd.read_csv(Path(__file__).resolve().parents[2] / "reports/id-distill/stage1/id_rirs.csv", keep_default_na=False)
bad = set(tp[tp.twin_peak_minus_direct_samples.astype(float).abs() > 2].rel)


def rows(a):
    de, bu = a[a.dataset == "dEchorate"], a[a.dataset == "BUT"]
    n8 = de[de.source != "S8"]
    yield "Overall", {"all ID": a, "dEchorate": de, "BUT": bu, "dEchorate without S8 (extra)": n8}
    yield "dEchorate, per array", {**dict(list(de.groupby("array"))), **{f"{k} without S8 (extra)": v for k, v in n8.groupby("array")}}
    yield "BUT, per room", dict(list(bu.groupby("room")))
    yield "dEchorate, per source", dict(list(de.groupby("source")))
    yield "dEchorate, per array and source", {" ".join(k): v for k, v in de.groupby(["array", "source"])}
    yield "BUT, per room and source", {" ".join(k): v for k, v in bu.groupby(["room", "source"])}
    yield "dEchorate, per configuration", {f"{k} (RT60 {v.RT60.iloc[0]:.2f} s)": v for k, v in de.groupby("room")}
    yield "dEchorate, RT60 against the corpus range (extra)", {
        "below 0.2 s": de[de.rt60_in_corpus == 0], "inside": de[de.rt60_in_corpus == 1],
        "below 0.2 s, without S8": n8[n8.rt60_in_corpus == 0], "inside, without S8": n8[n8.rt60_in_corpus == 1]}
    yield "Twin peak is the direct sound? (T6, extra)", {"yes": a[~a.rel.isin(bad)], "no": a[a.rel.isin(bad)]}


def f(x, s):
    return "–" if pd.isna(x) else format(x, s)


out = ["# Zero-shot evaluation of the locked model on the ID RIRs\n",
       "Locked `best.tar`; 20 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`. Each cell: **twin / measured**. "
       "Raw, folded and distance errors are clip-level means; edge fraction (predictions <= 10° or >= 170°), r(angle), order accuracy and within-microphone r use per-RIR medians. "
       "Flips = share of clips whose error is smaller after mirroring (180° − prediction) by more than 20°. r inside one source or one BUT source row rests on very few distinct angles.\n"]
T, M = list(rows(P["twin"])), list(rows(P["meas"]))
for (name, t), (_, m) in zip(T, M):
    out += [f"## {name}\n", "| set | RIRs | raw (°) | folded (°) | distance (m) | edge fraction | r(angle) | order acc. | within-mic r | flips |", "|" + "---|" * 10]
    for k in t:
        b = [block(x[k]) for x in (t, m)]
        fl = [(((x[k].pred_angle_deg - x[k].gt_angle_deg).abs() - (180 - x[k].pred_angle_deg - x[k].gt_angle_deg).abs()) > 20).mean() for x in (t, m)]
        c = [" / ".join(f(v[q], s) for v in b) for q, s in (("raw_mae_deg", ".1f"), ("fold_mae_deg", ".1f"), ("dist_mae_m", ".2f"), ("edge_fraction", ".2f"),
             ("corr_angle", "+.2f"), ("pair_order_acc", ".2f"), ("within_mic_r", "+.2f"))]
        out.append(f"| {k} | {b[0]['n_rirs']} | " + " | ".join(c) + f" | {fl[0]:.2f} / {fl[1]:.2f} |")
    out.append("")
p = Path(__file__).resolve().parents[2] / "reports/id-distill/stage1/zeroshot.md"
p.write_text("\n".join(out))
print(p.read_text())
