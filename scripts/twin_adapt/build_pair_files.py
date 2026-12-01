#!/usr/bin/env python3
"""Twin-adapt phase 1.3: measured-twin pair files read by the dataloader.

One .npz per pair (flat directory, unique basenames because MyDataset sorts RIR paths by basename):
  rir         measured RIR, 16 kHz, peak-normalised, shape (1, 1, T)
  rir_target  twin, shifted by an integer number of samples so its direct peak falls on the measured direct
              peak, scaled so its direct-peak value (sign included) equals the measured one, cropped/zero-padded
              to the measured length (mode "twin"); or a copy of ``rir`` (mode "meas", control arm)
  rir_dp      +-2 ms around the direct peak of rir_target (as dataset_RecRIR.gen_real_datapair cuts it)
  fs, RT60, room_sz, pos_rcv (1, 3), pos_src (1, 3)   rotated frame, from rotated_metadata.json
Measured direct peak: abs-max sample (the definition gen_real_datapair and the S4 hybrids use) for dEchorate; for
BUT the abs-max is often a reflection (occluded microphones), and BUT RIRs are delay-compensated, so the direct
peak is the abs-max within 1-5 ms (as in the BUT echo check). Twin direct peak: abs-max.

Alignment check (flag + exclude): residual r = (p_meas - p_twin) / fs, plus d_meas / 340 for BUT (BUT RIRs are
shifted by BUT's own measured delay); r minus its median within the loudspeaker type (``scenario.src_type``;
dEchorate directional and omnidirectional sources have latencies ~1.5 ms apart; BUT has one type) must be within
+-2 ms.

Usage:
  python scripts/twin_adapt/build_pair_files.py --dataset dechorate --meas-root ... --twin-root ... --out-root ...
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

FS = 16000
DP_HALF = int(FS * 0.0020)
TOL_S = 0.002


def peak_norm(x):
    p = float(np.max(np.abs(x)))
    return x / p if p > 1e-12 else x


def load_one(args):
    rel, meas_root, twin_root, dataset = args
    d = Path(meas_root) / rel
    meta = json.loads((d / "rotated_metadata.json").read_text(encoding="utf-8"))
    wav = sorted((d / "RIR").glob("*.wav"))[-1]
    m, fs = sf.read(str(wav), dtype="float64")
    t, fs_t = sf.read(str(Path(twin_root) / rel / "RIR" / "twin.wav"), dtype="float64")
    assert fs == FS and fs_t == FS, (rel, fs, fs_t)
    m = peak_norm(np.asarray(m).ravel())
    t = np.asarray(t).ravel()
    if dataset == "but":
        lo, hi = int(0.001 * FS), int(0.005 * FS)
        pm = lo + int(np.argmax(np.abs(m[lo:hi])))
    else:
        pm = int(np.argmax(np.abs(m)))
    pt = int(np.argmax(np.abs(t)))
    shift = pm - pt
    r = shift / FS
    if dataset == "but":
        r += float(meta["acoustics_from_mic_meta"]["rir_distance_m"]) / 340.0
    return rel, meta, str(wav), m, t, pm, pt, shift, r


def aligned_twin(m, t, pm, pt):
    n = len(m)
    out = np.zeros(n)
    shift = pm - pt
    lo_o, lo_t = max(0, shift), max(0, -shift)
    k = min(n - lo_o, len(t) - lo_t)
    if k > 0:
        out[lo_o:lo_o + k] = t[lo_t:lo_t + k]
    gain = m[pm] / out[pm] if abs(out[pm]) > 1e-12 else 0.0
    return out * gain, float(gain)


def dp_cut(x):
    idx = int(np.argmax(np.abs(x)))
    dp = np.zeros_like(x)
    lo, hi = max(0, idx - DP_HALF), idx + DP_HALF
    dp[lo:hi] = x[lo:hi]
    return dp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["dechorate", "but"], required=True)
    ap.add_argument("--meas-root", required=True)
    ap.add_argument("--twin-root", required=True)
    ap.add_argument("--out-root", required=True, help="writes <out-root>/twin/*.npz, <out-root>/meas/*.npz, index.csv")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    meas_root, out_root = Path(a.meas_root), Path(a.out_root)
    rels = sorted(str(p.parent.relative_to(meas_root)) for p in meas_root.rglob("rotated_metadata.json"))
    with ProcessPoolExecutor(a.workers) as ex:
        loaded = list(ex.map(load_one, [(r, a.meas_root, a.twin_root, a.dataset) for r in rels], chunksize=16))
    def grp(meta):
        return str((meta.get("scenario") or {}).get("src_type", "all"))
    groups = {}
    for x in loaded:
        groups.setdefault(grp(x[1]), []).append(x[8])
    med_by = {g: float(np.median(v)) for g, v in groups.items()}
    for mode in ("twin", "meas"):
        (out_root / mode).mkdir(parents=True, exist_ok=True)
    rows = []
    for rel, meta, wav, m, t, pm, pt, shift, r in loaded:
        rot = meta["rotated"]
        resid = r - med_by[grp(meta)]
        excluded = abs(resid) > TOL_S
        name = rel.replace("/", "__") + ".npz"
        row = {"rel": rel, "name": name, "meas_wav": wav, "p_meas": pm, "p_twin": pt, "shift_samples": shift,
               "residual_ms": 1000.0 * resid, "excluded": excluded, "src_type": grp(meta)}
        parts = rel.split("/")
        row.update(room=parts[0], mic=parts[1], source=parts[2])
        if not excluded:
            tgt, gain = aligned_twin(m, t, pm, pt)
            row["twin_gain"] = gain
            common = dict(
                fs=np.int64(FS), RT60=np.float64(rot["RT60"]),
                room_sz=np.array([rot["room_sz_x"], rot["room_sz_y"], rot["room_sz_z"]], dtype=np.float64),
                pos_rcv=np.array([[rot["mic_x"], rot["mic_y"], rot["mic_z"]]], dtype=np.float64),
                pos_src=np.array([[rot["source_x"], rot["source_y"], rot["source_z"]]], dtype=np.float64),
            )
            rir = m.astype(np.float32)[None, None]
            np.savez(out_root / "twin" / name, rir=rir, rir_target=tgt.astype(np.float32)[None, None],
                     rir_dp=dp_cut(tgt).astype(np.float32)[None, None], **common)
            np.savez(out_root / "meas" / name, rir=rir, rir_target=rir,
                     rir_dp=dp_cut(m).astype(np.float32)[None, None], **common)
            row["twin_path"] = str((out_root / "twin" / name).resolve())
            row["meas_path"] = str((out_root / "meas" / name).resolve())
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "index.csv", index=False)
    summ = {"n": len(df), "n_excluded": int(df.excluded.sum()), "residual_median_s_by_src_type": med_by,
            "excluded_by_room": df[df.excluded].groupby("room").size().to_dict(),
            "excluded_by_source": df[df.excluded].groupby("source").size().to_dict(),
            "shift_samples_quantiles": df.shift_samples.quantile([0, .05, .25, .5, .75, .95, 1]).to_dict(),
            "abs_residual_ms_quantiles": df.residual_ms.abs().quantile([.5, .9, .95, .99, 1]).to_dict()}
    (out_root / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
