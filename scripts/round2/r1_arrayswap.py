#!/usr/bin/env python3
"""R1, the missing column (handoff 3, task 3): A6 fine-tuned folds evaluated with metadata swapped between arrays.

Evaluation only. For each of the 17 A6 folds (mic fraction 80/60/40/20 % x 3 draws, array A0/A1, mic x source x 3)
the fine-tuned fold checkpoint `fold_*/last.pt` is scored on the fold's held-out RIRs exactly as A6 scored
preds_normal.csv (train_but_loso._score: 20 clips per RIR, seed 42, no evaluation noise, the A6 validation speech
list, 4 s), except that every held-out RIR takes the FiLM metadata of the matching microphone of the OTHER array in
the same room configuration (A0_Mk <-> A1_M(k+5); planner correction "Permutation control"). The donor row is any
dEchorate entry with that room/microphone group key (metadata is per room configuration x microphone).

Writes /storage/reie/experiments/r1-dechorate-controls/round2/arrayswap/<exp>/<fold>/preds_ft_arrayswap.csv
(never inside the A6 fold folders). Usage (repo root): $PY scripts/round2/r1_arrayswap.py --device cuda:0 [--part 0/2]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import toml
import torch

_ROOT = Path("/storage/reie/REC-RIR-LOCALIZATION")
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, "/storage/reie/experiments/r1-dechorate-controls")

from eval_but import _load_model, load_rotated_but_entries  # noqa: E402
from regen_preds_zero import CKPT, CONFIG, DATASET_ROOT, EXPS, _entries_for_fold  # noqa: E402
from train_but_loso import _filter_entries, _read_paths, _score  # noqa: E402
from trainer_inferencer.utils import initialize_module  # noqa: E402

OUT = Path("/storage/reie/experiments/r1-dechorate-controls/round2/arrayswap")


def swap_key(g: str) -> str:
    room, mic = g.rsplit("/", 1)
    m = re.fullmatch(r"A([01])_M(\d+)", mic)
    if m is None:
        raise ValueError(f"not an A0/A1 microphone: {g}")
    k = int(m.group(2))
    return f"{room}/{'A1_M%02d' % (k + 5) if m.group(1) == '0' else 'A0_M%02d' % (k - 5)}"


def attach_swap(test: list[dict], all_entries: list[dict]) -> list[dict]:
    first = {}
    for r in all_entries:
        first.setdefault(r["group_key"], r)
    out = []
    for r in test:
        c = dict(r)
        c["_film_row"] = first[swap_key(r["group_key"])]
        out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--part", default="0/1", help="i/n: this worker scores folds i, i+n, ...")
    ap.add_argument("--eval-batch", type=int, default=16)
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    dev = torch.device(a.device)
    config = toml.load(CONFIG)
    ma = config["model"]["args"]
    ac = dict(config.get("acoustic", {}).get("args") or {})
    max_rad = float(ma.get("max_rad_value", 13.0))
    kw = dict(speech_paths=_read_paths(_ROOT / "config/reie_validation_speech_local.txt"), noise_paths=[],
              transformfunc=initialize_module(config["acoustic"]["path"], ac), device=dev,
              num_angles=int(ma.get("num_angles", 181)), max_rad_value=max_rad, rad_resolution=float(ma.get("rad_resolution", 0.25)),
              seq_len=4.0, sr=int(ac.get("sr", 16000)), clips_per_rir=20, batch_size=a.eval_batch, num_workers=2, seed=42,
              volume_mode=str(config.get("dataloader", {}).get("args", {}).get("volume_mode", "drop")).strip().lower())
    entries = _filter_entries(load_rotated_but_entries(DATASET_ROOT), max_rad)
    folds = [fd for e in EXPS for fd in sorted(e.glob("fold_*")) if (fd / "summary.json").exists()]
    print(f"{len(folds)} folds; this worker: {folds[i::n] and len(folds[i::n])}", flush=True)
    for fd in folds[i::n]:
        out = OUT / fd.parent.name / fd.name
        dst = out / "preds_ft_arrayswap.csv"
        if dst.exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        summary = json.loads((fd / "summary.json").read_text())
        _, test = _entries_for_fold(entries, summary)
        assert len(test) == int(summary["n_test_rirs"]), fd
        model = _load_model(config, CKPT, dev)
        model.load_state_dict(torch.load(fd / "last.pt", map_location=dev, weights_only=False)["model"])
        s = _score(model, attach_swap(test, entries), film_mode="shuffle", **kw)
        with dst.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s["rows"][0].keys()))
            w.writeheader()
            w.writerows(s["rows"])
        (out / "info.json").write_text(json.dumps({"fold": str(fd), "ckpt": str(fd / "last.pt"), "n_test_rirs": len(test),
                                                   "clip_ang_mae": s["angle"]["mae_clip"], "clip_rad_mae": s["radius"]["mae_clip"],
                                                   "ft_normal_summary": summary.get("ft_normal")}, indent=1, default=float))
        print(f"{fd.parent.name}/{fd.name}: arrayswap clip ang {s['angle']['mae_clip']:.2f} rad {s['radius']['mae_clip']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
