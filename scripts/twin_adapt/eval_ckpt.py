#!/usr/bin/env python3
"""Twin-adapt checkpoint evaluation (phase 2.3 / 4.4 / 5).

  heldout-loss  sum of the three reconstruction losses (cln + rvb + rec, RIMag, as the trainer's validation)
                with twin targets on held-out-source pair files; fixed clips: validation speech (one clip per
                speech file, pair = index mod n_pairs), seed 42, SNR 20 dB, train noise list.
  synth-guard   angle/distance MAE on the first N clips of the cached round-2 synthetic test set
                (C2 held-out speech/noise, SNR U[5,20], test seed; same cache as A4-a). N=1000 guard, 5000 full.
  dechorate     scripts/eval_but.run on a dEchorate tree (standard protocol: 20 clips/RIR, SNR 20, seed 42,
                validation speech quick, train noise), film_mode normal and/or shuffle (metadata permuted
                between microphone positions).
  metrics       metric tables from per_entry_preds.csv (+ shuffle preds) with the best per-microphone constant.

Every result goes to <out>/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

CONFIG = PROJECT / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml"
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
PAIRS = Path("/storage/reie/data/twin-adapt-pairs")
SYN_CACHE = Path("/storage/reie/experiments/a4a-metadata-importance-full-test/full_test_cache_c2.pt")
SPEECH_VAL = PROJECT / "config/reie_validation_speech_quick.txt"
NOISE = PROJECT / "config/reie_train_noise.txt"
EVAL_TREES = Path("/storage/reie/data/twin-adapt-eval")
HELDOUT = ("S3", "S7")


# ----------------------------------------------------------------------------------------------- model
def load_model(ckpt: Path, device):
    import toml
    import torch
    from trainer_inferencer.utils import initialize_module

    cfg = toml.load(CONFIG)
    model = initialize_module(cfg["model"]["path"], args=cfg["model"]["args"])
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in state["model"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return model.to(device).eval(), cfg, state.get("epoch"), state.get("steps")


# ----------------------------------------------------------------------------------------------- held-out loss
def heldout_pair_list(trees, mode="twin"):
    paths = []
    for t in trees:
        idx = pd.read_csv(PAIRS / t / "index.csv")
        idx = idx[(~idx.excluded) & idx.source.isin(HELDOUT)]
        paths += list(idx[f"{mode}_path"])
    return sorted(paths)


def heldout_loss(ckpt: Path, device: str, trees, rooms=None, batch=8, seed=42):
    import tempfile

    import torch
    import torchaudio
    from torch.utils.data import DataLoader
    from dataset.dataset_RecRIR import MyDataset
    from trainer_inferencer.utils import initialize_module
    from trainer_inferencer.trainer_RecRIR import lossF_RIMag

    if rooms is not None:  # BUT room hold-out (arm A): pairs of the given rooms, all sources
        paths = []
        for t in trees:
            idx = pd.read_csv(PAIRS / t / "index.csv")
            idx = idx[(~idx.excluded) & idx.room.isin(rooms)]
            paths += list(idx["twin_path"])
        paths = sorted(paths)
    else:
        paths = heldout_pair_list(trees)
    model, cfg, ep, steps = load_model(ckpt, device)
    tf = initialize_module(cfg["acoustic"]["path"], cfg["acoustic"]["args"])
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(paths) + "\n")
        lst = f.name
    ds = MyDataset(str(SPEECH_VAL), lst, str(NOISE), snr_range=[20, 20], seq_len=4.0, noisy_proportion=1.0,
                   use_room_conditioning=True, volume_mode="drop")
    items = [(i, seed) for i in range(len(ds))]
    dl = DataLoader(items, batch_size=batch, num_workers=2, prefetch_factor=1,  # /dev/shm is 64 MB here
                    collate_fn=lambda b: [ds[x] for x in b])
    tot = defaultdict(float)
    n = 0
    with torch.no_grad():
        for batch_items in dl:
            noisy = torch.stack([b[0] for b in batch_items]).to(device)
            rev = torch.stack([b[1] for b in batch_items]).to(device)
            dp = torch.stack([b[2] for b in batch_items]).to(device)
            rp = torch.stack([b[7] for b in batch_items]).to(device)
            inp = tf.stft(noisy, output_type="complex")
            tgt = tf.stft(dp, output_type="complex")
            rvb = tf.stft(rev, output_type="complex")
            out = model(tf.preprocess(inp), room_params=rp)
            est_spch, est_ctf, est_rev = (tf.postprocess(o) for o in out[:3])
            recon = torchaudio.functional.convolve(tgt, est_ctf, mode="full")[..., : tgt.shape[-1]]
            k = noisy.shape[0]
            tot["loss_cln"] += float(lossF_RIMag(est_spch, tgt)) * k
            tot["loss_rvb"] += float(lossF_RIMag(est_rev, rvb)) * k
            tot["loss_rec"] += float(lossF_RIMag(recon, rvb)) * k
            n += k
    os.unlink(lst)
    res = {k: v / n for k, v in tot.items()}
    res["heldout_twin_loss"] = res["loss_cln"] + res["loss_rvb"] + res["loss_rec"]
    res.update(n_clips=n, n_pairs=len(paths), trees=list(trees), rooms=rooms, ckpt=str(ckpt), epoch=ep, steps=steps)
    return res


# ----------------------------------------------------------------------------------------------- synthetic guard
_SYN = None


def synth_guard(ckpt: Path, device: str, n: int = 1000, batch=32):
    import torch

    global _SYN
    if _SYN is None:
        c = torch.load(str(SYN_CACHE), map_location="cpu")
        _SYN = {k: c[k] for k in ("input_ft", "room_params", "angle_class", "radius_class")}
    model, cfg, ep, steps = load_model(ckpt, device)
    x = _SYN["input_ft"][:n].float()
    r = _SYN["room_params"][:n].float()[:, :7]
    a_gt, r_gt = _SYN["angle_class"][:n].long(), _SYN["radius_class"][:n].long()
    ang = torch.empty(len(x), dtype=torch.long)
    rad = torch.empty(len(x), dtype=torch.long)
    with torch.no_grad():
        for s in range(0, len(x), batch):
            out = model(x[s:s + batch].to(device), room_params=r[s:s + batch].to(device))
            ang[s:s + batch] = out[3].argmax(1).cpu()
            rad[s:s + batch] = out[4].argmax(1).cpu()
    res_m = float(cfg["dataloader"]["args"]["rad_resolution"])
    return {"angle_mae_deg": float((ang - a_gt).abs().float().mean()),
            "distance_mae_m": float((rad - r_gt).abs().float().mean() * res_m),
            "n": int(len(x)), "ckpt": str(ckpt), "epoch": ep, "steps": steps}


# ----------------------------------------------------------------------------------------------- dEchorate
def subset_tree(name: str, root: Path, sources) -> Path:
    """Tree of root restricted to the given sources. Sample dirs are real directories (Path.rglob does not
    follow directory symlinks); inside them rotated_metadata.json and RIR/ are symlinks to the original."""
    out = EVAL_TREES / name
    if (out / "_complete").exists():
        return out
    for mp in sorted(root.rglob("rotated_metadata.json")):
        rel = mp.parent.relative_to(root)
        if rel.parts[-1] in sources:
            d = out / rel
            d.mkdir(parents=True, exist_ok=True)
            for f in ("rotated_metadata.json", "RIR"):
                if not (d / f).exists():
                    os.symlink((mp.parent / f).resolve(), d / f)
    n = len(list(out.rglob("rotated_metadata.json")))
    assert n > 0, f"empty subset tree {out}"
    (out / "_complete").write_text(str(n))
    return out


def dechorate(ckpt: Path, device: str, out_dir: Path, subset: str, film_modes=("normal", "shuffle")):
    from scripts.eval_but import run

    root = Path("/storage/reie/data/dechorate-arr01")
    if subset == "heldout":
        root = subset_tree("dechorate-arr01-S3S7", root, HELDOUT)
    elif subset != "all":
        raise ValueError(subset)
    for fm in film_modes:
        od = out_dir / f"dechorate_{subset}_{fm}"
        if (od / "per_entry_preds.csv").is_file():
            continue
        run(config_path=CONFIG, checkpoint_path=ckpt, but_csv=None, dataset_root=root, speech_txt=SPEECH_VAL,
            noise_txt=NOISE, clips_per_rir=20, seq_len=4.0, snr_range=(20.0, 20.0), noisy_proportion=1.0,
            out_dir=od, device_str=device, no_room_conditioning=False, estimate_rt60=False, batch_size=32,
            num_workers=4, seed=42, filter_to_film_volume_range=True, film_mode=fm, volume_mode="drop")


# ----------------------------------------------------------------------------------------------- metrics
def _parts(rir_path: str):
    room = mic = src = ""
    for p in Path(rir_path).parts:
        if p.startswith("dEchorate_"):
            room = p
        elif re.fullmatch(r"A\d+_M\d+", p):
            mic = p
        elif re.fullmatch(r"S\d+", p):
            src = p
    return room, mic, src


def fold_err(p, g):
    return np.minimum(np.abs(p - g), np.abs(p - (180.0 - g)))


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load_preds(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rms = df["rir_path"].map(_parts)
    df["room"], df["mic"], df["source"] = zip(*rms)
    df["array"] = df["mic"].str.split("_").str[0]
    return df


TRAIN_SOURCES = ("S0", "S1", "S2", "S6", "S8")
_TRUTH = None


def truth_table(root: Path = Path("/storage/reie/data/dechorate-arr01")) -> pd.DataFrame:
    """True angle/radius of every A0/A1 RIR (rotated frame, as eval_but computes them)."""
    global _TRUTH
    if _TRUTH is None:
        from scripts.eval_but import load_rotated_but_entries
        rows = []
        for e in load_rotated_but_entries(root):
            room, mic, src = _parts(e["rir_path"])
            rows.append({"room": room, "mic": mic, "source": src,
                         "ga": float(e["angle_deg"]), "gr": float(e["radius_m"])})
        _TRUTH = pd.DataFrame(rows)
    return _TRUTH


def trainsrc_constant(g: pd.DataFrame, train_sources=TRAIN_SOURCES) -> dict:
    """Constant per (room configuration, microphone) = median of the true angle (distance) of the TRAINING
    sources at that microphone, applied to the evaluated RIRs (g: one row per RIR with room, mic, ga, gr).
    This is the reference for held-out-source comparisons (author decision 2026-12-01)."""
    t = truth_table()
    t = t[t.source.isin(train_sources)].groupby(["room", "mic"]).agg(ca=("ga", "median"), cr=("gr", "median"))
    m = g.join(t, on=["room", "mic"])
    ok = m.ca.notna()
    return {"trainsrc_const_raw_mae_deg": float((m.ca[ok] - m.ga[ok]).abs().mean()),
            "trainsrc_const_fold_mae_deg": float(fold_err(m.ca[ok].values, m.ga[ok].values).mean()),
            "trainsrc_const_dist_mae_m": float((m.cr[ok] - m.gr[ok]).abs().mean()),
            "trainsrc_const_n_rirs": int(ok.sum()), "trainsrc_const_sources": list(train_sources)}


def block(df: pd.DataFrame, train_sources=None) -> dict:
    """Clip-level raw/folded/distance MAE; edge fraction and correlations from per-RIR medians."""
    if len(df) == 0:
        return {"n_rirs": 0}
    g = df.groupby("rir_path").agg(pa=("pred_angle_deg", "median"), ga=("gt_angle_deg", "first"),
                                    pr=("pred_radius_m", "median"), gr=("gt_radius_m", "first"),
                                    room=("room", "first"), mic=("mic", "first"))
    # "const_*" = ORACLE per-microphone constant: per (room configuration, microphone) median of the true values
    # of these same RIRs (not a gate for held-out sources; see trainsrc_constant)
    const_a = g.groupby(["room", "mic"]).ga.transform("median")
    const_r = g.groupby(["room", "mic"]).gr.transform("median")
    return {
        "n_rirs": int(len(g)), "n_clips": int(len(df)),
        "raw_mae_deg": float((df.pred_angle_deg - df.gt_angle_deg).abs().mean()),
        "fold_mae_deg": float(fold_err(df.pred_angle_deg.values, df.gt_angle_deg.values).mean()),
        "dist_mae_m": float((df.pred_radius_m - df.gt_radius_m).abs().mean()),
        "raw_mae_deg_rir_median": float((g.pa - g.ga).abs().mean()),
        "fold_mae_deg_rir_median": float(fold_err(g.pa.values, g.ga.values).mean()),
        "dist_mae_m_rir_median": float((g.pr - g.gr).abs().mean()),
        "edge_fraction": float(((g.pa <= 10) | (g.pa >= 170)).mean()),
        "corr_angle": _corr(g.pa, g.ga), "corr_dist": _corr(g.pr, g.gr),
        "const_raw_mae_deg": float((const_a - g.ga).abs().mean()),
        "const_fold_mae_deg": float(fold_err(const_a.values, g.ga.values).mean()),
        "const_dist_mae_m": float((const_r - g.gr).abs().mean()),
        **(trainsrc_constant(g, train_sources) if train_sources else {}),
    }


def metrics(preds_csv: Path, shuffle_csv: Path = None) -> dict:
    df = load_preds(preds_csv)
    sh = load_preds(shuffle_csv) if shuffle_csv and Path(shuffle_csv).is_file() else None
    groups = {"overall": df, "without_S8": df[df.source != "S8"], "heldout_S3_S7": df[df.source.isin(HELDOUT)],
              "heldout_S3_S7_without_S8": df[df.source.isin(HELDOUT)]}
    ts = {"heldout_S3_S7": TRAIN_SOURCES, "heldout_S3_S7_without_S8": TRAIN_SOURCES}
    out = {k: block(v, ts.get(k)) for k, v in groups.items() if len(v)}
    out["by_source"] = {s: block(v) for s, v in df.groupby("source")}
    out["by_array"] = {a: block(v) for a, v in df.groupby("array")}
    out["by_room"] = {r: block(v) for r, v in df.groupby("room")}
    if sh is not None:
        shg = {"overall": sh, "without_S8": sh[sh.source != "S8"], "heldout_S3_S7": sh[sh.source.isin(HELDOUT)]}
        out["permuted_metadata"] = {k: block(v, ts.get(k)) for k, v in shg.items() if len(v)}
    return out


def flat_row(m: dict, key: str) -> dict:
    b = m.get(key, {})
    p = m.get("permuted_metadata", {}).get(key, {})
    return {"raw": b.get("raw_mae_deg"), "fold": b.get("fold_mae_deg"), "dist": b.get("dist_mae_m"),
            "edge": b.get("edge_fraction"), "corr_a": b.get("corr_angle"),
            "trainsrc_const_raw": b.get("trainsrc_const_raw_mae_deg"), "oracle_const_raw": b.get("const_raw_mae_deg"),
            "raw_rir_median": b.get("raw_mae_deg_rir_median"),
            "const_dist": b.get("const_dist_mae_m"), "perm_raw": p.get("raw_mae_deg"), "n_rirs": b.get("n_rirs")}


# ----------------------------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["heldout-loss", "synth-guard", "dechorate", "metrics", "all"])
    ap.add_argument("--ckpt", default=str(LOCKED))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--trees", nargs="*", default=["dechorate-arrX", "dechorate-arr01"])
    ap.add_argument("--rooms", nargs="*", default=None)
    ap.add_argument("--n-synth", type=int, default=1000)
    ap.add_argument("--subset", default="heldout", choices=["heldout", "all"])
    ap.add_argument("--film-modes", nargs="*", default=["normal", "shuffle"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = Path(a.ckpt)
    tag = f"_{a.tag}" if a.tag else ""

    def dump(name, obj):
        (out / f"{name}{tag}.json").write_text(json.dumps(obj, indent=2, default=float))
        print(name, json.dumps(obj, default=float)[:600], flush=True)

    if a.cmd in ("heldout-loss", "all"):
        dump("heldout_loss", heldout_loss(ck, a.device, a.trees, a.rooms))
    if a.cmd in ("synth-guard", "all"):
        dump(f"synth_guard_{a.n_synth}", synth_guard(ck, a.device, a.n_synth))
    if a.cmd in ("dechorate", "all"):
        dechorate(ck, a.device, out, a.subset, a.film_modes)
    if a.cmd in ("metrics", "all", "dechorate"):
        for subset in ("heldout", "all"):
            p = out / f"dechorate_{subset}_normal" / "per_entry_preds.csv"
            if p.is_file():
                dump(f"dechorate_{subset}_metrics", metrics(p, out / f"dechorate_{subset}_shuffle" / "per_entry_preds.csv"))


if __name__ == "__main__":
    main()
