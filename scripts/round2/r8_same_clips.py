"""R8.1 on the SAME 5000 clips as the locked model / audio-only / A8 rows of R4 (CPU).

Builds the standard-protocol loader exactly as the R4 cache was built (scripts/eval_audio_vs_film._build_eval_dataloader,
test RIR list, C2 speech/noise lists, SNR U[5, 20], 4 s, seed 2024, one clip per RIR), checks the first batch against
the cached STFT features, and runs the three Neri checkpoints on every clip in one pass.
Distance MAE is reported against the continuous label and against the 0.25 m class label used by our model's metric.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import toml
import torch

REPO = Path("/storage/reie/REC-RIR-LOCALIZATION")
NERI = Path("/storage/reie/experiments/a7-neri-baselines")
CACHE = Path("/storage/reie/experiments/a4a-metadata-importance-full-test/full_test_cache_c2.pt")
CONFIG = REPO / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml"
VARIANTS = ("dist_only", "dist_angle", "dist_angle_meta")
# (name, variant, checkpoint): round-1 30k checkpoints and the R8.2 100k checkpoints
CKPTS = [(f"{v}_30k", v, NERI / f"best_{v}.pt") for v in VARIANTS] + \
        [(f"{v}_100k", v, NERI / "r8_100k" / f"best_{v}.pt") for v in VARIANTS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", required=True)
    ap.add_argument("--noise", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(NERI))
    from scripts.eval_audio_vs_film import _build_eval_dataloader
    from trainer_inferencer.utils import initialize_module
    from neri_on_our_corpus import SeldNetOurs, mirror_fold_err

    cfg = toml.load(CONFIG)
    dl = cfg["dataloader"]["args"]
    loader, meta = _build_eval_dataloader(cfg, snr_range=list(dl["snr_range"]), rir_pathlist=dl["rir_pathlist"][2],
                                          src_pathlist=os.path.abspath(a.speech), noise_pathlist=os.path.abspath(a.noise),
                                          batchsize=16, seed=int(dl["seeds"][2]), seq_len=float(dl["seq_lenlist"][2]),
                                          num_workers=a.workers)
    ds = loader.dataset
    tf = initialize_module(cfg["acoustic"]["path"], cfg["acoustic"]["args"])
    models = {}
    epochs = {}
    for name, v, path in CKPTS:
        m = SeldNetOurs(kernels="freq", n_grus=2, features_set="all", att_conf="onSpec",
                        predict_angle=v != "dist_only", use_meta=v == "dist_angle_meta")
        ck = torch.load(path, map_location="cpu")
        m.load_state_dict(ck["model"])
        models[name] = m.eval()
        epochs[name] = (str(path), ck.get("epoch"))

    cache = torch.load(CACHE, map_location="cpu", mmap=True)
    rows = {n: {"d": [], "a": []} for n in models}
    gt_d, gt_dq, gt_a = [], [], []
    seen, check = 0, None
    with torch.no_grad():
        for b in loader:
            noisy, rir_paths, ang_cls, rad_cls, room = b[0], b[4], b[5], b[6], b[7]
            if check is None:
                ft = tf.preprocess(tf.stft(noisy, output_type="complex"))
                ref = cache["input_ft"][: ft.shape[0]]
                check = {"max_abs_diff_first_batch": float((ft - ref).abs().max()),
                         "ref_max_abs": float(ref.abs().max()),
                         "angle_class_equal": bool(torch.equal(ang_cls, cache["angle_class"][: ft.shape[0]])),
                         "room_equal": bool(torch.allclose(room, cache["room_params"][: ft.shape[0]]))}
                print("cache check", check, flush=True)
            dist = torch.tensor([ds.localization_map[os.path.normpath(p)][1] for p in rir_paths], dtype=torch.float32)
            gt_d.append(dist)
            gt_dq.append(rad_cls.float() * float(dl["rad_resolution"]))
            gt_a.append(ang_cls.float())
            wav = noisy.squeeze(1).float()
            for v, m in models.items():
                out = m(wav, room.float())
                rows[v]["d"].append(out["distance_m"].reshape(-1))
                if "angle_logits" in out:
                    rows[v]["a"].append(torch.argmax(out["angle_logits"], dim=1).float())
            seen += noisy.shape[0]
            if seen % 400 == 0:
                print(seen, flush=True)
    gd, gq, ga = torch.cat(gt_d), torch.cat(gt_dq), torch.cat(gt_a)
    res = {"n": int(gd.numel()), "seed": int(dl["seeds"][2]), "snr": list(dl["snr_range"]), "speech": a.speech,
           "noise": a.noise, "cache_check": check, "variants": {}}
    for v in models:
        pd = torch.cat(rows[v]["d"])
        r = {"distance_mae_m_continuous": float((pd - gd).abs().mean()),
             "distance_mae_m_vs_class_label": float((pd - gq).abs().mean())}
        if rows[v]["a"]:
            pa = torch.cat(rows[v]["a"])
            ok = ga >= 0
            r["angle_mae_deg"] = float((pa[ok] - ga[ok]).abs().mean())
            r["mirror_folded_angle_mae_deg"] = float(mirror_fold_err(pa[ok], ga[ok]).mean())
            r["n_angle"] = int(ok.sum())
        r["checkpoint"], r["ckpt_epoch"] = epochs[v]
        res["variants"][v] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
