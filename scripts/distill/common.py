"""Distillation pilot (reports/distill/EXPERIMENTS_DISTILL.md): shared pieces.

- paths and source split (training S0, S1, S2, S6; held-out S3, S7; S8 excluded);
- labels of the A0/A1 pair files (rotated frame, as scripts/eval_but.py computes them);
- PairDataset: one clip per item, heard through the twin (teacher input) and through the measurement (student
  input) with the same speech crop, the same noise segment and the same noise gain;
- model loading (optionally with the D-film early FiLM sites) and the hooks that read z and H.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import toml
import torch
import torchaudio.functional as AF

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

CONFIG = PROJECT / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml"
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
PAIR_DIR = Path("/storage/reie/data/twin-adapt-pairs/dechorate-arr01")
MEAS_ROOT = Path("/storage/reie/data/dechorate-arr01")
TWIN_ROOT = Path("/storage/reie/data/dechorate-arr01-twin/exact")
EXP = Path("/storage/reie/experiments/distill")
TRAIN_SPEECH = PROJECT / "config/reie_train_speech_quick.txt"
TRAIN_NOISE = PROJECT / "config/reie_train_noise.txt"
VAL_SPEECH = PROJECT / "config/reie_validation_speech_quick.txt"

TRAIN_SOURCES = ("S0", "S1", "S2", "S6")
HELDOUT = ("S3", "S7")
EXCLUDED_SOURCES = ("S8",)


def locked_cfg() -> dict:
    return toml.load(CONFIG)


# ----------------------------------------------------------------------------------------------- pairs, labels
_LABELS = None


def labels() -> pd.DataFrame:
    """True angle/radius per measured A0/A1 RIR (rotated frame), from eval_but's own entry loader."""
    global _LABELS
    if _LABELS is None:
        from scripts.eval_but import load_rotated_but_entries
        rows = [{"meas_wav": os.path.normpath(e["rir_path"]), "angle_deg": float(e["angle_deg"]),
                 "radius_m": float(e["radius_m"])} for e in load_rotated_but_entries(MEAS_ROOT)]
        _LABELS = pd.DataFrame(rows)
    return _LABELS


def pair_table(sources) -> pd.DataFrame:
    """Aligned pairs (2 ms check passed) of the given sources, with labels. Never contains S8."""
    idx = pd.read_csv(PAIR_DIR / "index.csv")
    idx = idx[(~idx.excluded) & idx.source.isin(sources)].copy()
    assert not idx.source.isin(EXCLUDED_SOURCES).any()
    idx["meas_wav"] = idx.meas_wav.map(os.path.normpath)
    idx = idx.merge(labels(), on="meas_wav", how="left", validate="one_to_one")
    assert idx.angle_deg.notna().all(), "pair without label"
    return idx.sort_values("name").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- dataset
class PairDataset(torch.utils.data.Dataset):
    """Item k -> (teacher_noisy [1, T], student_noisy [1, T], room_params [7], angle_class, radius_class, k).

    Clip construction follows dataset.dataset_RecRIR.MyDataset.__getitem__ for .npz RIRs:
    - speech: peak-normalised, random 4 s crop (cut_or_pad of the direct-path signal, same indices for both);
    - responses: `rir` (measured) and `rir_target` (twin), both divided by max|rir|; direct path `rir_dp` / the
      same scale;
    - noise gain from the direct-path speech power (MyDataset uses targetSNR = speech * rir_dp for .npz files);
      the same noise segment times the same gain is added to both;
    - each input normalised by its own peak (as MyDataset normalises `noisy`).
    Randomness of item k comes from np.random.default_rng([seed, k]): the pair, speech file, noise file, SNR,
    and crops. Labels use MyDataset's class mapping.
    """

    def __init__(self, pairs: pd.DataFrame, speech_txt: Path, noise_txt: Path, snr_range=(5.0, 20.0),
                 seq_len: float = 4.0, seed: int = 2024, length: int = 10 ** 9, fixed_pair: bool = False,
                 balance_col: Optional[str] = None):
        from dataset.dataset_RecRIR import MyDataset

        cfg = locked_cfg()["dataloader"]["args"]
        self.pairs = pairs.reset_index(drop=True)
        self.speech = sorted([os.path.normpath(l.strip()) for l in open(speech_txt) if l.strip()],
                             key=os.path.basename)
        self.noise = sorted([os.path.normpath(l.strip()) for l in open(noise_txt) if l.strip()],
                            key=os.path.basename)
        self.snr_range = snr_range
        self.seq_len = seq_len
        self.seed = seed
        self.length = length
        self.fixed_pair = fixed_pair  # item k uses pair k % n (evaluation-style sweeps)
        # balance_col (D-big): item k first draws a group uniformly from the sorted values of this column, then a
        # pair uniformly within the group (with replacement). group_of(k) gives the drawn group.
        self.balance_col = balance_col
        if balance_col is not None:
            self.groups = sorted(self.pairs[balance_col].unique())
            self.rows_of = {g: np.flatnonzero(self.pairs[balance_col].values == g) for g in self.groups}
        # helper instance for load_wav / cut_or_pad / room params / class mapping (its own lists are unused)
        h = MyDataset.__new__(MyDataset)
        h.sr = 16000
        h.use_room_conditioning = True
        h.volume_mode = "drop"
        h.volume_constant = 0.5
        h.volume_shuffle_seed = 2024
        h._shuffled_volume_by_path = {}
        h._rt60_min, h._rt60_max = 0.1, 1.5
        h._room_sz_max = 15.0
        h._log_vol_min, h._log_vol_max = float(np.log(10.0)), float(np.log(1000.0))
        h.num_angles = int(cfg["num_angles"])
        h.max_rad_value = float(cfg["max_rad_value"])
        h.rad_resolution = float(cfg["rad_resolution"])
        h.eps = 1e-32  # BaseDataset.eps
        self.h = h

    def __len__(self):
        return self.length

    def group_of(self, k: int):
        """The group item k draws (same first draw as __getitem__)."""
        rng = np.random.default_rng([self.seed, int(k)])
        return self.groups[int(rng.integers(len(self.groups)))]

    def room_params(self, npz_path: str) -> torch.Tensor:
        d = np.load(npz_path)
        rp = self.h._extract_room_params(d)
        rng = np.random.default_rng(0)
        return self.h._apply_volume_mode(rp, npz_path, rng)

    def __getitem__(self, k: int):
        h = self.h
        rng = np.random.default_rng([self.seed, int(k)])
        if self.balance_col is not None:
            g = self.groups[int(rng.integers(len(self.groups)))]
            prow = self.pairs.iloc[int(self.rows_of[g][int(rng.integers(len(self.rows_of[g])))])]
        elif self.fixed_pair:
            prow = self.pairs.iloc[k % len(self.pairs)]
        else:
            prow = self.pairs.iloc[int(rng.integers(len(self.pairs)))]
        sp = self.speech[int(rng.integers(len(self.speech)))]
        nz = self.noise[int(rng.integers(len(self.noise)))]
        snr = float(rng.uniform(*self.snr_range))

        source = h.load_wav(sp, h.sr, None, rng)
        if source.abs().max() > 0:
            source = source / source.abs().max()
        source, _, _ = h.cut_or_pad(source, self.seq_len, False, rng)

        d = np.load(prow.twin_path)
        rir = torch.tensor(d["rir"][0, 0], dtype=torch.float32)
        tgt = torch.tensor(d["rir_target"][0, 0], dtype=torch.float32)
        dp = torch.tensor(d["rir_dp"][0, 0], dtype=torch.float32)
        scale = rir.abs().max()
        rir, tgt, dp = rir / scale, tgt / scale, dp / scale
        rp = h._apply_volume_mode(h._extract_room_params(d), str(prow.twin_path), rng)

        rev_s = AF.fftconvolve(source, rir, mode="full")
        rev_t = AF.fftconvolve(source, tgt, mode="full")
        direct = AF.fftconvolve(source, dp, mode="full")
        direct, b, e = h.cut_or_pad(direct, self.seq_len, False, rng)
        rev_s, rev_t = rev_s[b:e], rev_t[b:e]

        noise = h.load_wav(nz, h.sr, None, rng)
        noise, _, _ = h.cut_or_pad(noise, (rev_s.shape[-1] + 1) / h.sr, True, rng)
        noise = noise[..., : rev_s.shape[-1]]
        gain = (10 ** (-snr / 10) * direct.pow(2).mean() / (noise.pow(2).mean() + h.eps)).sqrt()
        noise = noise * gain
        x_s = rev_s + noise
        x_t = rev_t + noise
        x_s = x_s / (x_s.abs().max() + h.eps)
        x_t = x_t / (x_t.abs().max() + h.eps)
        a = torch.tensor(h._angle_to_class(float(prow.angle_deg)), dtype=torch.long)
        r = torch.tensor(h._radius_to_class(float(prow.radius_m)), dtype=torch.long)
        return x_t.unsqueeze(0), x_s.unsqueeze(0), rp, a, r, int(k)


def collate(batch):
    xt, xs, rp, a, r, k = zip(*batch)
    return torch.stack(xt), torch.stack(xs), torch.stack(rp), torch.stack(a), torch.stack(r), list(k)


# ----------------------------------------------------------------------------------------------- model
def build_model(film_early_sites: bool = False):
    from trainer_inferencer.utils import initialize_module
    cfg = locked_cfg()
    args = dict(cfg["model"]["args"])
    if film_early_sites:
        args["film_early_sites"] = True
    return initialize_module(cfg["model"]["path"], args=args)


def load_state(model, ckpt: Path, allow_missing_prefixes=()):
    """Load as eval_but/_load_model and the trainer do ('module.' stripped). Only keys starting with one of
    allow_missing_prefixes may be missing (the new D-film sites); nothing may be unexpected."""
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in state["model"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [m for m in missing if not m.startswith(tuple(allow_missing_prefixes))] if allow_missing_prefixes else missing
    assert not bad and not unexpected, (bad[:5], unexpected[:5])
    return state


class Taps:
    """Forward hooks: H = output of the last CTF trunk layer [B, F, T, C]; z = input of angle_fc1 [B, C]
    (output of embedding_1dconv after film_conditioner)."""

    def __init__(self, model):
        self.H = None
        self.z = None
        self._h = [model.ctf_layers[-1].register_forward_hook(self._on_h),
                   model.angle_fc1.register_forward_pre_hook(self._on_z)]

    def _on_h(self, mod, inp, out):
        self.H = out

    def _on_z(self, mod, inp):
        self.z = inp[0]

    def remove(self):
        for h in self._h:
            h.remove()


def transform():
    from trainer_inferencer.utils import initialize_module
    cfg = locked_cfg()
    return initialize_module(cfg["acoustic"]["path"], cfg["acoustic"]["args"])


def features(tf, wav):
    """wav [B, 1, T] -> model input, exactly as the trainer (stft complex64 -> preprocess)."""
    return tf.preprocess(tf.stft(wav, output_type="complex").to(dtype=torch.complex64))
