#!/usr/bin/env python3
"""Pre-flight checks of the distillation pilot (EXPERIMENTS_DISTILL.md, "Pre-flight checks"; ANSWERS.md).

  identity   D-film model (early FiLM sites, identity-initialised) loaded from the locked checkpoint vs the locked
             model, 20 clips, all five outputs, fp32, eval mode; also with room_params=None (bypass). Max |diff| < 1e-5.
  teacher    locked model, dEchorate protocol (20 clips/RIR, SNR 20 dB, seed 42, validation speech quick, train
             noise), on the stored twin `rir_target` (191 aligned S3 + S7 pairs) and on the original `exact` twin of
             the same 191 RIRs. Check 1: raw MAE within 1 deg. Check 2 (rir_target): sign accuracy of d >= 0.85
             and within-microphone r >= 0.6.
  sigma      sigma_d (z, 96 dims) and sigma_c (H, 96 channels, over frequency and frames) of the teacher on twin
             inputs of 2000 clips of the training pairs (PairDataset seed 7, SNR U[5, 20], training speech and
             noise lists); saved to /storage/reie/experiments/distill/sigma.pt.
Writes /storage/reie/experiments/distill/preflight/preflight.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONFIG, EXP, HELDOUT, LOCKED, TRAIN_NOISE, TRAIN_SOURCES, TRAIN_SPEECH, VAL_SPEECH, PairDataset,  # noqa
                    Taps, build_model, collate, features, load_state, pair_table, transform)
from metrics import block, load_preds, within_mic  # noqa: E402

OUT = EXP / "preflight"
TREES = Path("/storage/reie/data/distill-eval")


def dump(obj):
    p = OUT / "preflight.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur.update(obj)
    p.write_text(json.dumps(cur, indent=2, default=float))
    print(json.dumps(obj, indent=2, default=float), flush=True)


def identity(dev):
    tf = transform()
    m0 = build_model(False)
    load_state(m0, LOCKED)
    m1 = build_model(True)
    load_state(m1, LOCKED, allow_missing_prefixes=("film_early_",))
    m0, m1 = m0.to(dev).eval(), m1.to(dev).eval()
    ds = PairDataset(pair_table(TRAIN_SOURCES), TRAIN_SPEECH, TRAIN_NOISE, seed=11)
    res = {"n_clips": 20, "max_abs_diff_metadata": 0.0, "max_abs_diff_none": 0.0}
    with torch.no_grad():
        for s in range(0, 20, 4):
            xt, xs, rp, a, r, k = collate([ds[i] for i in range(s, s + 4)])
            x = features(tf, xs.to(dev))
            for key, rpp in (("max_abs_diff_metadata", rp.to(dev)), ("max_abs_diff_none", None)):
                o0 = m0(x, room_params=rpp)
                o1 = m1(x, room_params=rpp)
                d = max(float((u - v).abs().max()) for u, v in zip(o0, o1))
                res[key] = max(res[key], d)
    res["pass"] = bool(res["max_abs_diff_metadata"] < 1e-5 and res["max_abs_diff_none"] < 1e-5)
    res["n_new_film_tensors"] = sum(1 for n, _ in m1.named_parameters() if n.startswith("film_early_"))
    dump({"identity": res})
    return res


def eval_tree(tree: Path, out: Path, dev):
    from scripts.eval_but import run
    if not (out / "per_entry_preds.csv").is_file():
        run(config_path=CONFIG, checkpoint_path=LOCKED, but_csv=None, dataset_root=tree, speech_txt=VAL_SPEECH,
            noise_txt=TRAIN_NOISE, clips_per_rir=20, seq_len=4.0, snr_range=(20.0, 20.0), noisy_proportion=1.0,
            out_dir=out, device_str=dev, no_room_conditioning=False, estimate_rt60=False, batch_size=32,
            num_workers=2, seed=42, filter_to_film_volume_range=True, film_mode="normal", volume_mode="drop")
    return load_preds(out / "per_entry_preds.csv")


def teacher(dev):
    tgt = eval_tree(TREES / "target_S3S7", OUT / "locked_on_rir_target", dev)
    ext = eval_tree(TREES / "twin_S3S7_aligned", OUT / "locked_on_exact_aligned", dev)
    bt, be = block(tgt), block(ext)
    wm = within_mic(tgt)
    res = {
        "rir_target": {k: bt[k] for k in ("n_rirs", "n_clips", "raw_mae_deg", "fold_mae_deg", "dist_mae_m",
                                          "edge_fraction", "corr_angle")},
        "exact_same_191": {k: be[k] for k in ("n_rirs", "n_clips", "raw_mae_deg", "fold_mae_deg", "dist_mae_m",
                                              "edge_fraction", "corr_angle")},
        "within_mic_rir_target": wm,
        "within_mic_exact_same_191": within_mic(ext),
    }
    res["check1_abs_raw_diff_deg"] = abs(bt["raw_mae_deg"] - be["raw_mae_deg"])
    res["check1_pass"] = bool(res["check1_abs_raw_diff_deg"] <= 1.0)
    res["check2_pass"] = bool(wm["sign_acc"] >= 0.85 and wm["within_mic_r"] >= 0.6)
    dump({"teacher": res})
    return res


def sigma(dev, n=2000, batch=8):
    from torch.amp import autocast
    tf = transform()
    m = build_model(False)
    load_state(m, LOCKED)
    m = m.to(dev).eval()
    taps = Taps(m)
    ds = PairDataset(pair_table(TRAIN_SOURCES), TRAIN_SPEECH, TRAIN_NOISE, seed=7)
    dl = torch.utils.data.DataLoader(range(n), batch_size=batch, num_workers=2, prefetch_factor=1,
                                     collate_fn=lambda b: collate([ds[i] for i in b]))
    zs, zq, hs, hq, nz, nh = 0, 0, 0, 0, 0, 0
    with torch.no_grad():
        for xt, xs, rp, a, r, k in dl:
            with autocast(dtype=torch.float16, device_type="cuda"):
                m(features(tf, xt.to(dev)), room_params=rp.to(dev))
            z = taps.z.double()
            H = taps.H.double()  # [B, F, T, C]
            zs, zq, nz = zs + z.sum(0), zq + (z * z).sum(0), nz + z.shape[0]
            hs = hs + H.sum((0, 1, 2))
            hq = hq + (H * H).sum((0, 1, 2))
            nh += H.shape[0] * H.shape[1] * H.shape[2]
    sd = ((zq / nz - (zs / nz) ** 2).clamp_min(0)).sqrt().float().cpu()
    sc = ((hq / nh - (hs / nh) ** 2).clamp_min(0)).sqrt().float().cpu()
    torch.save({"sigma_d": sd, "sigma_c": sc, "n_clips": nz, "seed": 7, "H_shape_FTC": list(H.shape[1:])},
               EXP / "sigma.pt")
    dump({"sigma": {"n_clips": int(nz), "sigma_d_min": float(sd.min()), "sigma_d_median": float(sd.median()),
                    "sigma_d_max": float(sd.max()), "sigma_c_min": float(sc.min()),
                    "sigma_c_median": float(sc.median()), "sigma_c_max": float(sc.max()),
                    "file": str(EXP / "sigma.pt")}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["identity", "teacher", "sigma"])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for w in a.what:
        {"identity": identity, "teacher": teacher, "sigma": sigma}[w](a.device)


if __name__ == "__main__":
    main()
