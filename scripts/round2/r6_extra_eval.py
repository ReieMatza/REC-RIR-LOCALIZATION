#!/usr/bin/env python3
"""R6 (twin-adapt phase 3, one source held out per fold): the per-RIR predictions the fold run does not save.

Evaluation only, for every fold that has summary.json + last.pt in
/storage/reie/experiments/twin-adapt/phase3-source-holdout-g{0,1}/fold_0<i>_S<k>:
  preds_zero_normal.csv      the locked model (epoch 40) on the held-out source's RIRs (train_but_loso scores this
                             but writes only its metrics);
  preds_ft_arrayswap.csv     the fold checkpoint with every RIR's metadata taken from the matching microphone of the
                             other array in the same room configuration (A0_Mk <-> A1_M(k+5); planner correction).
Same scoring as the fold run (train_but_loso._score: 20 clips per RIR, seed 42, no evaluation noise, the local
validation speech list, 4 s). Outputs go to /storage/reie/experiments/twin-adapt/r6-extra/<fold>/ (never into the
fold folders). Usage (repo root): $PY scripts/round2/r6_extra_eval.py [--part i/n]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

_ROOT = Path("/storage/reie/REC-RIR-LOCALIZATION")
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT / "scripts/round2"))
sys.path.insert(0, "/storage/reie/experiments/r1-dechorate-controls")

import toml  # noqa: E402
from eval_but import _load_model, load_rotated_but_entries  # noqa: E402
from r1_arrayswap import attach_swap  # noqa: E402
from regen_preds_zero import CKPT, CONFIG, DATASET_ROOT  # noqa: E402
from train_but_loso import _filter_entries, _read_paths, _score, _source_id  # noqa: E402
from trainer_inferencer.utils import initialize_module  # noqa: E402

SRC = Path("/storage/reie/experiments/twin-adapt")
OUT = SRC / "r6-extra"


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    dev = torch.device("cuda:0")
    config = toml.load(CONFIG)
    ma = config["model"]["args"]
    ac = dict(config.get("acoustic", {}).get("args") or {})
    max_rad = float(ma.get("max_rad_value", 13.0))
    kw = dict(speech_paths=_read_paths(_ROOT / "config/reie_validation_speech_local.txt"), noise_paths=[],
              transformfunc=initialize_module(config["acoustic"]["path"], ac), device=dev,
              num_angles=int(ma.get("num_angles", 181)), max_rad_value=max_rad, rad_resolution=float(ma.get("rad_resolution", 0.25)),
              seq_len=4.0, sr=int(ac.get("sr", 16000)), clips_per_rir=20, batch_size=16, num_workers=2, seed=42,
              volume_mode=str(config.get("dataloader", {}).get("args", {}).get("volume_mode", "drop")).strip().lower())
    entries = _filter_entries(load_rotated_but_entries(DATASET_ROOT), max_rad)
    folds = sorted((fd for g in ("g0", "g1") for fd in (SRC / f"phase3-source-holdout-{g}").glob("fold_0?_S?")
                    if (fd / "summary.json").exists() and (fd / "last.pt").exists()), key=lambda p: p.name)
    print("folds:", [f.name for f in folds], flush=True)
    for fd in folds[i::n]:
        hold = fd.name.split("_")[-1]
        test = [dict(r) for r in entries if _source_id(r) == hold]
        s = json.loads((fd / "summary.json").read_text())
        out = OUT / fd.name
        out.mkdir(parents=True, exist_ok=True)
        info = {"fold": str(fd), "hold": hold, "n_test_rirs": len(test), "summary_n_test": s.get("n_test_rirs")}
        if not (out / "preds_zero_normal.csv").exists():
            m = _load_model(config, CKPT, dev)
            z = _score(m, test, film_mode="normal", **kw)
            write(out / "preds_zero_normal.csv", z["rows"])
            info["zero_clip_ang_mae"], info["zero_summary"] = z["angle"]["mae_clip"], s.get("zero_normal")
            del m
        if not (out / "preds_ft_arrayswap.csv").exists():
            m = _load_model(config, CKPT, dev)
            m.load_state_dict(torch.load(fd / "last.pt", map_location=dev, weights_only=False)["model"])
            w = _score(m, attach_swap(test, entries), film_mode="shuffle", **kw)
            write(out / "preds_ft_arrayswap.csv", w["rows"])
            info["arrayswap_clip_ang_mae"] = w["angle"]["mae_clip"]
            del m
        (out / "info.json").write_text(json.dumps(info, indent=1, default=float))
        print(fd.name, json.dumps(info, default=float), flush=True)
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
