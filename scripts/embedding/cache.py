#!/usr/bin/env python3
"""Embedding headroom test, stage H0 (reports/embedding/EXPERIMENTS_EMBEDDING_HEADROOM.md): the feature cache.

The locked model (best.tar, eval mode, fp32) with return_embedding=True gives x_CTF [B, 257, 1, 96], the input of the embedding stage.
Per set, under /storage/reie/experiments/embedding/cache/<set>/:
  x.npy       float16 [N, 257, 96]       x_CTF
  room.npy    float32 [N, 7]             the room metadata the model receives
  labels.csv  one row per clip           angle/radius class (the classes the locked model trains on) and raw values, RIR path (+ ids)
  info.json   protocol, counts, time

Sets:
  train_s11, train_s12  locked training RIR list, 1 clip per RIR each (2 per RIR together), training speech/noise lists, SNR U[5, 20], 4 s,
                        the locked trainer's MyDataset (noisy_proportion 1), seeds 11 and 12. So that the two realisations also differ in the
                        speech file, the speech list is permuted with numpy rng(seed) before the per-RIR assignment (the loader would
                        otherwise give RIR i the same speech file in both).
  val                   locked validation RIR list, 1 clip per RIR, the trainer's validation lists (validation speech, training noise),
                        SNR U[5, 20], 6 s (the trainer's validation length), seed 13
  test                  the standard protocol's 5 000 clips: the input features cached for the 19.557 deg reference
                        (full_test_cache_c2.pt, built with the loader of scripts/round2/r8_same_clips.py: test list, C2 lists, SNR U[5, 20],
                        4 s, seed 2024); raw labels from the localization CSV in test-list order (checked against the cached classes)
  dech_meas, dech_twin  the 685 dEchorate ID RIRs, measured with clamped metadata (stage 1c tree) and their HT twins (stage 1b tree, the
                        same clamped metadata), E1 protocol through scripts/eval_but.run (20 clips per RIR, SNR 20 dB, seed 42,
                        validation speech quick, training noise); x_CTF and room metadata captured by a pre-hook on embedding_1dconv
  check                 the locked model's own embedding stage and heads on the cached test features against 19.557 deg / 0.258 m,
                        and on the dEchorate measured cache against the direct forward pass (eval_but's predictions)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import toml
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/distill")]
CONFIG = REPO / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml"
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
CACHE = Path("/storage/reie/experiments/embedding/cache")
TEST_INPUT = Path("/storage/reie/experiments/a4a-metadata-importance-full-test/full_test_cache_c2.pt")
IDX = Path("/storage/reie/experiments/id-distill")
TREES = {"dech_meas": IDX / "stage1c/meas_clamped", "dech_twin": IDX / "stage1b/twins/HT"}


def model(dev):
    from common import build_model, load_state
    m = build_model(False); load_state(m, LOCKED)
    return m.to(dev).eval()


class Writer:
    def __init__(self, name, n):
        self.d = CACHE / name
        self.d.mkdir(parents=True, exist_ok=True)
        self.x = np.lib.format.open_memmap(self.d / "x.tmp.npy", mode="w+", dtype=np.float16, shape=(n, 257, 96))
        self.room = np.zeros((n, 7), np.float32)
        self.i, self.rows = 0, []

    def add(self, x, room, rows):
        b = x.shape[0]
        self.x[self.i:self.i + b] = x.squeeze(2).cpu().numpy().astype(np.float16)
        self.room[self.i:self.i + b] = room[:, :7].cpu().numpy()
        self.i += b
        self.rows += rows

    def close(self, info):
        assert self.i == self.x.shape[0] == len(self.rows), (self.i, self.x.shape, len(self.rows))
        self.x.flush(); del self.x
        os.replace(self.d / "x.tmp.npy", self.d / "x.npy")
        np.save(self.d / "room.npy", self.room)
        pd.DataFrame(self.rows).to_csv(self.d / "labels.csv", index=False)
        (self.d / "info.json").write_text(json.dumps(info, indent=1))


def corpus(name, dev, workers=16, batch=32):
    from scripts.eval_audio_vs_film import _build_eval_dataloader
    from common import features, transform
    cfg = toml.load(CONFIG); dl = cfg["dataloader"]["args"]
    if name.startswith("train"):
        seed = int(name.split("_s")[1]); split, rl, sp, seq = 0, dl["rir_pathlist"][0], dl["src_pathlist"][0], float(dl["seq_lenlist"][0])
    else:
        seed, split, rl, sp, seq = 13, 1, dl["rir_pathlist"][1], dl["src_pathlist"][1], float(dl["seq_lenlist"][1])
    loader, meta = _build_eval_dataloader(cfg, snr_range=list(dl["snr_range"]), rir_pathlist=rl, src_pathlist=sp, noise_pathlist=dl["noise_pathlist"][split],
                                          batchsize=batch, seed=seed, seq_len=seq, num_workers=workers)
    ds = loader.dataset
    if name.startswith("train"):  # independent speech assignment per realisation (see the module docstring)
        sl = list(ds.source_pathlist)
        perm = np.random.default_rng(seed).permutation(len(sl))
        ds.source_pathlist = [sl[i] for i in perm]
    n = len(ds)
    # /dev/shm is 64 MB on this host: workers return numpy arrays (pickled through a pipe), not tensors (shared memory)
    np_collate = lambda items: (np.stack([it[0].numpy() for it in items]), None, None, None, [it[4] for it in items],
                                np.array([int(it[5]) for it in items]), np.array([int(it[6]) for it in items]), np.stack([it[7].numpy() for it in items]))  # noqa: E731
    loader = torch.utils.data.DataLoader(ds, sampler=loader.sampler, batch_size=batch, num_workers=workers, prefetch_factor=2, collate_fn=np_collate, persistent_workers=False, drop_last=False)
    m, tf, w = model(dev), transform(), Writer(name, n)
    t0 = time.time()
    with torch.no_grad():
        for bi, b in enumerate(loader):
            noisy, rir, ac, rc, room = torch.from_numpy(b[0]), b[4], b[5], b[6], torch.from_numpy(b[7])
            x = m(features(tf, noisy.to(dev)), return_embedding=True, room_params=room.to(dev))
            rows = []
            for j, p in enumerate(rir):
                a_, r_ = ds.localization_map[os.path.normpath(p)]
                rows.append({"rir_path": p, "angle_class": int(ac[j]), "radius_class": int(rc[j]), "angle_deg": float(a_), "radius_m": float(r_)})
            w.add(x, room, rows)
            if bi % 50 == 0:
                print(f"{name} {w.i}/{n} {time.time() - t0:.0f} s", flush=True)
    w.close({"set": name, "n": n, "seed": seed, "rir_list": rl, "speech": sp, "noise": dl["noise_pathlist"][split], "snr": list(dl["snr_range"]), "seq_len_s": seq,
             "speech_permuted_with_seed": name.startswith("train"), "seconds": time.time() - t0})


def test(dev, batch=32):
    from common import locked_cfg
    c = torch.load(TEST_INPUT, map_location="cpu")
    lst = [l.strip() for l in open(REPO / c["meta"]["rir_pathlist"]) if l.strip()]
    loc = pd.read_csv(toml.load(CONFIG)["dataloader"]["args"]["localization_csv"])
    loc["k"] = loc.rir_path.map(os.path.normpath); loc = loc.set_index("k")
    m, n, t0 = model(dev), len(c["input_ft"]), time.time()
    assert n == len(lst) == 5000
    w = Writer("test", n)
    with torch.no_grad():
        for i in range(0, n, batch):
            x = m(c["input_ft"][i:i + batch].float().to(dev), return_embedding=True, room_params=c["room_params"][i:i + batch].float().to(dev))
            rows = []
            for j in range(i, min(i + batch, n)):
                p = os.path.normpath(lst[j]); a_, r_ = float(loc.angle_deg[p]), float(loc.radius_m[p])
                rows.append({"rir_path": lst[j], "angle_class": int(c["angle_class"][j]), "radius_class": int(c["radius_class"][j]), "angle_deg": a_, "radius_m": r_})
            w.add(x, c["room_params"][i:i + batch].float(), rows)
    lab = pd.DataFrame(w.rows)
    res = float(locked_cfg()["dataloader"]["args"]["rad_resolution"])
    from dataset.dataset_RecRIR import MyDataset
    dl = toml.load(CONFIG)["dataloader"]["args"]
    h = MyDataset.__new__(MyDataset); h.num_angles, h.max_rad_value, h.rad_resolution = int(dl["num_angles"]), float(dl["max_rad_value"]), res
    assert all(h._angle_to_class(a_) == c_ for a_, c_ in zip(lab.angle_deg, lab.angle_class)) and all(h._radius_to_class(r_) == c_ for r_, c_ in zip(lab.radius_m, lab.radius_class)), "raw labels out of order"
    w.close({"set": "test", "n": n, "source": str(TEST_INPUT), **c["meta"], "seconds": time.time() - t0})


def dech(name, dev):
    import scripts.eval_but as eb
    from big_eval import dech as run_dech
    cap = {"x": [], "rp": []}
    orig = eb._load_model

    def load(config, ckpt, device):
        m = orig(config, ckpt, device)
        m.embedding_1dconv.register_forward_pre_hook(lambda mod, args, kw: (cap["x"].append(args[0].detach().half().cpu()), cap["rp"].append(kw["room_params"].detach().cpu())) and None, with_kwargs=True)
        return m
    eb._load_model = load
    out = CACHE / name / "eval"
    if (out / "per_entry_preds.csv").exists():
        (out / "per_entry_preds.csv").unlink()
    t0 = time.time()
    csv = run_dech(LOCKED, TREES[name], out, "normal", dev)
    eb._load_model = orig
    p = pd.read_csv(csv)
    x, rp = torch.cat(cap["x"]), torch.cat(cap["rp"])
    assert len(x) == len(p) == 685 * 20, (len(x), len(p))
    parts = p.rir_path.map(lambda s: Path(s).parts[-5:-2])
    p["room"], p["mic"], p["source"] = zip(*parts)
    p["array"] = p.mic.str[:2]
    w = Writer(name, len(p))
    w.add(x.float(), rp, p.rename(columns={"gt_angle_class": "angle_class", "gt_radius_class": "radius_class", "gt_angle_deg": "angle_deg", "gt_radius_m": "radius_m"})[
        ["rir_path", "room", "mic", "array", "source", "clip_idx", "angle_class", "radius_class", "angle_deg", "radius_m", "pred_angle_class", "pred_radius_class"]].to_dict("records"))
    w.close({"set": name, "n": len(p), "tree": str(TREES[name]), "protocol": "eval_but: 20 clips per RIR, SNR 20 dB, seed 42, validation speech quick, train noise, clamped metadata", "seconds": time.time() - t0})


def heads_locked(m, x, rp):
    """The locked model's own path from x_CTF to the logits (model/RecRIR.py forward after return_embedding)."""
    e = m.embedding_1dconv(x, room_params=rp)
    if m.use_film and m.film_conditioner is not None:
        g, b = m.film_conditioner(rp); e = g * e + b
    a = m.angle_act1(m.angle_fc1(e))
    if m.film_angle_1 is not None:
        g, b = m.film_angle_1(rp); a = g * a + b
    a = m.angle_act2(m.angle_fc2(m.angle_drop1(a)))
    if m.film_angle_2 is not None:
        g, b = m.film_angle_2(rp); a = g * a + b
    al = m.angle_fc3(m.angle_drop2(a))
    ri = e
    if m.film_radius is not None:
        g, b = m.film_radius(rp); ri = g * ri + b
    return al, m.radius_head(ri)


def check(dev):
    m, out = model(dev), {}
    for name in ("test", "dech_meas"):
        d = CACHE / name
        x, rp, lab = np.load(d / "x.npy", mmap_mode="r"), torch.tensor(np.load(d / "room.npy")), pd.read_csv(d / "labels.csv")
        pa, pr = [], []
        with torch.no_grad():
            for i in range(0, len(x), 256):
                al, rl = heads_locked(m, torch.tensor(np.asarray(x[i:i + 256])).float().unsqueeze(2).to(dev), rp[i:i + 256].to(dev))
                pa.append(al.argmax(1).cpu()); pr.append(rl.argmax(1).cpu())
        pa, pr = torch.cat(pa).numpy(), torch.cat(pr).numpy()
        if name == "test":
            out[name] = {"angle_mae_deg": float(np.abs(pa - lab.angle_class).mean()), "distance_mae_m": float(np.abs(pr - lab.radius_class).mean() * .25), "n": len(lab),
                         "reference": {"angle_mae_deg": 19.557, "distance_mae_m": 0.258}}
            out[name]["pass"] = abs(out[name]["angle_mae_deg"] - 19.557) <= .05 and abs(out[name]["distance_mae_m"] - .258) <= .002
        else:
            k = 100
            out[name] = {"n_compared": len(lab), "first_100_angle_class_equal": int((pa[:k] == lab.pred_angle_class[:k]).sum()), "first_100_radius_class_equal": int((pr[:k] == lab.pred_radius_class[:k]).sum()),
                         "all_angle_class_equal": int((pa == lab.pred_angle_class).sum()), "all_radius_class_equal": int((pr == lab.pred_radius_class).sum()),
                         "angle_mae_cache_vs_direct_deg": float(np.abs(pa - lab.angle_class).mean() - np.abs(lab.pred_angle_class - lab.angle_class).mean())}
            out[name]["pass"] = abs(out[name]["angle_mae_cache_vs_direct_deg"]) <= .05 and out[name]["first_100_angle_class_equal"] >= 98
    (CACHE / "check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train_s11", "train_s12", "val", "test", "dech_meas", "dech_twin", "check"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    if a.what.startswith(("train", "val")):
        corpus(a.what, a.device, a.workers)
    elif a.what == "test":
        test(a.device)
    elif a.what == "check":
        check(a.device)
    else:
        dech(a.what, a.device)
