"""R3: does the loader output carry a level or timing cue? Empirical part (CPU only).

Builds clips exactly as the test loader does (dataset.dataset_RecRIR.MyDataset, shuffle=False,
repeat=False, SNR U[5, 20] dB, 4 s, test seed 2024), one clip per RIR for the first N test RIRs,
and correlates per-clip quantities with the true source distance.

Usage:
  python scripts/round2/r3_level_timing.py --speech SPEECH.txt --noise NOISE.txt --n 1000 --out OUT.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

REPO = "/storage/reie/REC-RIR-LOCALIZATION"
CORPUS = "rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033"
RIR_LIST = f"config/{CORPUS}/reie-test-rir.txt"
LOC_CSV = f"/storage/reie/data/rec-rir/{CORPUS}/rir_localization.csv"
C = 343.0


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return {"pearson": float(stats.pearsonr(x, y)[0]), "spearman": float(stats.spearmanr(x, y)[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", required=True)
    ap.add_argument("--noise", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.chdir(REPO)
    sys.path.insert(0, REPO)
    from dataset.dataset_RecRIR import MyDataset

    ds = MyDataset(os.path.abspath(a.speech), RIR_LIST, os.path.abspath(a.noise), [5, 20], 4.0, 16000,
                   shuffle=False, noisy_proportion=1, repeat=False, localization_csv=LOC_CSV,
                   use_room_conditioning=False)
    # One clip per RIR (as in the R4 / Neri test wrappers): speech list repeated to the RIR count.
    n_rir = len(ds.rir_pathlist)
    sp = list(ds.source_pathlist)
    ds.source_pathlist = (sp * ((n_rir + len(sp) - 1) // len(sp)))[:n_rir]
    ds.length = n_rir

    rows = []
    for i in range(a.n):
        noisy, reverb, target, _src, rir_path, _ac, _rc, _rp = ds[(i, a.seed)]
        noisy = noisy.squeeze(0).numpy().astype(np.float64)
        reverb = reverb.squeeze(0).numpy().astype(np.float64)
        target = target.squeeze(0).numpy().astype(np.float64)
        d = np.load(rir_path, allow_pickle=True)
        rir = d["rir"][0, 0].astype(np.float64)
        dp = d["rir_dp"][0, 0].astype(np.float64)
        dist_geo = float(np.linalg.norm(d["pos_src"][0] - d["pos_rcv"][0]))
        _ang, dist = ds.localization_map[os.path.normpath(rir_path)]
        fs = int(d["fs"])
        rows.append({
            "dist": float(dist),
            "dist_geo": dist_geo,
            "rt60": float(d["RT60"]),
            "rms_noisy_out": float(np.sqrt(np.mean(noisy ** 2))),
            "peak_noisy_out": float(np.max(np.abs(noisy))),
            "rms_reverb_out": float(np.sqrt(np.mean(reverb ** 2))),
            "rms_target_out": float(np.sqrt(np.mean(target ** 2))),
            "rir_raw_peak": float(np.max(np.abs(rir))),
            "rir_argmax_s": float(np.argmax(np.abs(rir)) / fs),
            "dp_argmax_s": float(np.argmax(np.abs(dp)) / fs),
            "tof_s": float(dist_geo / C),
            "drr_db": float(10 * np.log10(np.sum(dp ** 2) / max(np.sum(rir ** 2) - np.sum(dp ** 2), 1e-20))),
            "rir_len": int(rir.shape[-1]),
        })
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{a.n}", flush=True)

    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    dist = col["dist"]
    res = {
        "n_clips": a.n, "seed": a.seed, "snr": [5, 20], "seq_len_s": 4.0,
        "speech_list": a.speech, "noise_list": a.noise, "rir_list": RIR_LIST,
        "dist_csv_vs_geometry_max_abs_m": float(np.max(np.abs(dist - col["dist_geo"]))),
        "dist_range_m": [float(dist.min()), float(dist.max())],
        # level after the loader (what the network sees)
        "rms_noisy_out_vs_dist": corr(col["rms_noisy_out"], dist),
        "log_rms_noisy_out_vs_log_dist": corr(np.log(col["rms_noisy_out"]), np.log(dist)),
        "rms_reverb_out_vs_dist": corr(col["rms_reverb_out"], dist),
        "rms_target_out_vs_dist": corr(col["rms_target_out"], dist),
        "peak_noisy_out_minmax": [float(col["peak_noisy_out"].min()), float(col["peak_noisy_out"].max())],
        "rms_noisy_out_quantiles": [float(q) for q in np.quantile(col["rms_noisy_out"], [0.05, 0.5, 0.95])],
        # level before normalisation (what the RIR file carries)
        "log_rir_raw_peak_vs_log_dist": corr(np.log(col["rir_raw_peak"]), np.log(dist)),
        "log_rir_raw_peak_vs_log_dist_slope": float(np.polyfit(np.log(dist), np.log(col["rir_raw_peak"]), 1)[0]),
        # the remaining physical cue
        "drr_db_vs_dist": corr(col["drr_db"], dist),
        "rms_noisy_out_vs_drr": corr(col["rms_noisy_out"], col["drr_db"]),
        "rms_noisy_out_vs_rt60": corr(col["rms_noisy_out"], col["rt60"]),
        # timing in the RIR file
        "rir_peak_minus_tof_ms_quantiles": [float(q) for q in np.quantile(1e3 * (col["rir_argmax_s"] - col["tof_s"]), [0.0, 0.05, 0.5, 0.95, 1.0])],
        "frac_rir_peak_within_1ms_of_tof": float(np.mean(np.abs(col["rir_argmax_s"] - col["tof_s"]) <= 1e-3)),
        "dp_peak_minus_tof_ms_quantiles": [float(q) for q in np.quantile(1e3 * (col["dp_argmax_s"] - col["tof_s"]), [0.0, 0.5, 1.0])],
        "rir_len_samples_minmax": [int(col["rir_len"].min()), int(col["rir_len"].max())],
        "tof_ms_minmax": [float(1e3 * col["tof_s"].min()), float(1e3 * col["tof_s"].max())],
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    np.savez(os.path.splitext(a.out)[0] + "_clips.npz", **col)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
