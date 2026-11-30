#!/usr/bin/env python3
"""RIR peak editor for dEchorate: one microphone-source pair, its twin, and the locked model.

Load one measured RIR and its simulated twin, look at their early parts side by side
with the expected image-source arrival times, attenuate (or replace with the twin)
chosen time regions of the measured RIR, and evaluate the model on the original,
the edited and the twin RIR with the same speech and noise clips.

Clips are built with ``scripts/eval_but.py::ButRirDataset`` at the same dataset
index as the full dEchorate evaluation, so the "measured" row reproduces the
per-clip predictions of the standard evaluation exactly (check with
``--reference-csv``).

Run on the cluster, then open it through an SSH tunnel:

    python tools/rir_editor/rir_editor_app.py --device cuda:0
    # on your laptop:  ssh -L 7860:localhost:7860 reie-ssh4   ->  http://localhost:7860

Command-line check without the UI:

    python tools/rir_editor/rir_editor_app.py --selftest \
        --pair dEchorate_011111/A0_M02/S1 --edit gain,4.0,6.0,-20 \
        --reference-csv /path/to/B1/per_entry_preds.csv
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, hilbert

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
import eval_but as EB  # noqa: E402  (same helpers as the standard evaluation)

# ---------------------------------------------------------------------------
# Defaults (standard dEchorate protocol of the side quest / R2 / R10 / T0)
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    measured_root="/storage/reie/data/dechorate-arr01",
    twin_roots=[
        "exact=/storage/reie/data/dechorate-arr01-twin/exact",
        "wall-pattern(C0)=/storage/reie/data/dechorate-arr01-twin/spectral-t0b/C0",
        "FA=/storage/reie/data/dechorate-arr01-twin/spectral-t0b/FA",
        "FAE=/storage/reie/data/dechorate-arr01-twin/spectral-t0b/FAE",
    ],
    config="config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml",
    ckpt="/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar",
    speech_txt="config/reie_validation_speech_quick.txt",
    noise_txt="config/reie_train_noise.txt",
    clips=20,
    seq_len=4.0,
    snr=20.0,
    seed=42,
    c=345.844,  # dEchorate room temperature 24 degC (as in side-quest S1)
    out_dir="/storage/reie/experiments/rir-editor",
)

EDIT_COLUMNS = ["action", "start_ms", "end_ms", "gain_db", "fade_ms"]
PEAK_COLUMNS = ["#", "t_ms", "amp_dB_re_direct", "nearest_image_ms", "delta_ms",
                "image", "explained", "twin_amp_dB_re_direct"]


# ---------------------------------------------------------------------------
# Signal helpers (pure numpy)
# ---------------------------------------------------------------------------
def direct_index(h: np.ndarray, sr: int) -> int:
    """First sample reaching 50 % of the peak, refined to the local |h| maximum within 1 ms."""
    a = np.abs(h)
    thr = 0.5 * a.max()
    i0 = int(np.argmax(a >= thr))
    w = max(1, int(round(1e-3 * sr)))
    return i0 + int(np.argmax(a[i0:i0 + w]))


def image_arrivals(room, src, mic, c: float, t_max_s: float) -> List[dict]:
    """All shoebox image sources arriving within t_max_s after the direct sound.

    Returns dicts with delay_ms (relative to the direct sound), order and a label.
    Axis convention of the rotated frame: y = 0 is the near wall.
    """
    room = np.asarray(room, float)
    src = np.asarray(src, float)
    mic = np.asarray(mic, float)
    d0 = float(np.linalg.norm(src - mic))
    reach = d0 + c * t_max_s
    names = {0: ("x=0", "x=Lx"), 1: ("y=0 near wall", "y=Ly far wall"), 2: ("floor", "ceiling")}
    per_axis = []
    for ax in range(3):
        L = room[ax]
        nmax = int(math.ceil(reach / (2 * L))) + 1
        opts = []
        for n in range(-nmax, nmax + 1):
            for u in (0, 1):
                coord = (1 - 2 * u) * src[ax] + 2 * n * L
                order = abs(n - u) + abs(n)
                lab = None
                if order == 1:
                    lab = names[ax][0] if n == 0 else names[ax][1]
                opts.append((coord, order, lab))
        per_axis.append(opts)
    out = []
    for xc, xo, xl in per_axis[0]:
        dx2 = (xc - mic[0]) ** 2
        if math.sqrt(dx2) > reach:
            continue
        for yc, yo, yl in per_axis[1]:
            dxy2 = dx2 + (yc - mic[1]) ** 2
            if math.sqrt(dxy2) > reach:
                continue
            for zc, zo, zl in per_axis[2]:
                order = xo + yo + zo
                if order == 0:
                    continue
                d = math.sqrt(dxy2 + (zc - mic[2]) ** 2)
                delay = (d - d0) / c
                if 0.0 < delay <= t_max_s:
                    if order == 1:
                        label = xl or yl or zl
                    else:
                        label = f"order {order}"
                    out.append({"delay_ms": 1e3 * delay, "order": order, "label": label})
    out.sort(key=lambda r: r["delay_ms"])
    return out


def detect_peaks(h: np.ndarray, sr: int, t0: int, max_ms: float, prom_rel: float,
                 images: List[dict], tol_ms: float, twin: Optional[np.ndarray],
                 max_order: int = 2) -> List[dict]:
    """Peaks of |h| between 0.3 ms and max_ms after the direct sound, matched to image arrivals.

    Only images up to max_order count as explanations: in a room this size hundreds of
    images arrive within 50 ms, so with all orders every peak would match something.
    """
    images = [im for im in images if im["order"] <= max_order]
    a = np.abs(h)
    a0 = a[t0]
    lo = t0 + max(1, int(round(0.3e-3 * sr)))
    hi = min(len(h), t0 + int(round(max_ms * 1e-3 * sr)) + 1)
    seg = a[lo:hi]
    idx, _ = find_peaks(seg, prominence=prom_rel * a0, distance=max(1, int(round(0.2e-3 * sr))))
    delays = np.array([im["delay_ms"] for im in images]) if images else np.zeros(0)
    rows = []
    for k, i in enumerate(idx):
        n = lo + int(i)
        t_ms = 1e3 * (n - t0) / sr
        if delays.size:
            j = int(np.argmin(np.abs(delays - t_ms)))
            near, dlt, lab = float(delays[j]), float(t_ms - delays[j]), images[j]["label"]
        else:
            near, dlt, lab = float("nan"), float("nan"), ""
        tw = float("nan")
        if twin is not None:
            w = max(1, int(round(tol_ms * 1e-3 * sr)))
            seg_t = np.abs(twin[max(0, n - w):n + w + 1])
            if seg_t.size:
                tw = 20 * np.log10(max(seg_t.max(), 1e-9) / max(abs(twin[t0]), 1e-9))
        rows.append({
            "#": k + 1,
            "t_ms": round(t_ms, 3),
            "amp_dB_re_direct": round(20 * np.log10(a[n] / a0), 1),
            "nearest_image_ms": round(near, 3),
            "delta_ms": round(dlt, 3),
            "image": lab,
            "explained": bool(abs(dlt) <= tol_ms) if np.isfinite(dlt) else False,
            "twin_amp_dB_re_direct": round(tw, 1) if np.isfinite(tw) else None,
        })
    return rows


def align_twin(meas: np.ndarray, twin: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
    """Shift the twin so its direct sound sits on the measured one; match direct amplitude and sign."""
    tm, tt = direct_index(meas, sr), direct_index(twin, sr)
    shift = tm - tt
    out = np.zeros_like(meas)
    src_lo, dst_lo = max(0, -shift), max(0, shift)
    n = min(len(twin) - src_lo, len(out) - dst_lo)
    if n > 0:
        out[dst_lo:dst_lo + n] = twin[src_lo:src_lo + n]
    if abs(out[tm]) > 0:
        out *= meas[tm] / out[tm]
    return out, shift


def region_window(n: int, sr: int, t0: int, start_ms: float, end_ms: float, fade_ms: float) -> np.ndarray:
    """1 inside [start, end] (ms after the direct sound), raised-cosine fades of fade_ms outside."""
    t = (np.arange(n) - t0) / sr * 1e3
    w = np.zeros(n)
    w[(t >= start_ms) & (t <= end_ms)] = 1.0
    if fade_ms > 0:
        r = (t >= start_ms - fade_ms) & (t < start_ms)
        w[r] = 0.5 - 0.5 * np.cos(np.pi * (t[r] - (start_ms - fade_ms)) / fade_ms)
        r = (t > end_ms) & (t <= end_ms + fade_ms)
        w[r] = 0.5 + 0.5 * np.cos(np.pi * (t[r] - end_ms) / fade_ms)
    return w


def apply_edits(meas: np.ndarray, twin_al: Optional[np.ndarray], edits: List[dict], sr: int, t0: int) -> np.ndarray:
    """Apply the edit rows in order. gain: scale the region; twin: crossfade the aligned twin in."""
    h = meas.copy()
    for e in edits:
        w = region_window(len(h), sr, t0, float(e["start_ms"]), float(e["end_ms"]), float(e.get("fade_ms", 0.25)))
        if e["action"] == "gain":
            g = 10 ** (float(e["gain_db"]) / 20.0)
            h = h * (1.0 + (g - 1.0) * w)
        elif e["action"] == "twin":
            if twin_al is None:
                raise ValueError("edit 'twin' needs a twin RIR")
            h = h * (1.0 - w) + twin_al * w
        else:
            raise ValueError(f"unknown action {e['action']!r} (use 'gain' or 'twin')")
    return h


def parse_edits(df) -> List[dict]:
    """Edit table (pandas DataFrame or list of rows) -> list of dicts; empty rows skipped."""
    rows = df.values.tolist() if hasattr(df, "values") else list(df or [])
    out = []
    for r in rows:
        if not r or r[0] in (None, "") or str(r[0]).strip() == "":
            continue
        action = str(r[0]).strip().lower()
        start, end = float(r[1]), float(r[2])
        if end < start:
            start, end = end, start
        gain = float(r[3]) if r[3] not in (None, "") else 0.0
        fade = float(r[4]) if len(r) > 4 and r[4] not in (None, "") else 0.25
        out.append({"action": action, "start_ms": start, "end_ms": end, "gain_db": gain, "fade_ms": fade})
    return out


def early_spectrum(h: np.ndarray, sr: int, t0: int, win_ms: float = 50.0, nfft: int = 8192):
    """Magnitude spectrum (dB) of [direct - 1 ms, direct + win_ms], 1/6-octave smoothed."""
    lo = max(0, t0 - int(1e-3 * sr))
    hi = min(len(h), t0 + int(win_ms * 1e-3 * sr))
    seg = h[lo:hi].copy()
    taper = max(2, int(2e-3 * sr))
    if len(seg) > 2 * taper:
        seg[-taper:] *= np.hanning(2 * taper)[taper:]
    X = np.abs(np.fft.rfft(seg, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / sr)
    sm = np.empty_like(X)
    for i, fi in enumerate(f):
        if fi <= 0:
            sm[i] = X[i]
            continue
        m = (f >= fi * 2 ** (-1 / 12)) & (f <= fi * 2 ** (1 / 12))
        sm[i] = X[m].mean()
    return f[1:], 10 * np.log10(sm[1:] + 1e-12)


# ---------------------------------------------------------------------------
# Data index
# ---------------------------------------------------------------------------
@dataclass
class Pair:
    rel: str
    room: str
    mic: str
    src: str
    rir_idx: int
    row: dict
    twin_wavs: Dict[str, Optional[str]] = field(default_factory=dict)


class DataIndex:
    def __init__(self, measured_root: str, twin_roots: Dict[str, str], max_rad_value: float):
        root = Path(measured_root).resolve()
        entries = EB.load_rotated_but_entries(root)
        for row in entries:
            row.setdefault("group_key", f"{row.get('room', '?')}/{row.get('mic_id', '?')}")
        # same filters and order as eval_but.run(), so rir_idx matches the full evaluation
        entries, _ = EB._split_by_model_radius_range(entries, max_rad_value)
        entries, _ = EB._split_by_film_volume_range(entries)
        self.entries = entries
        self.root = root
        self.twin_roots = {k: Path(v) for k, v in twin_roots.items() if Path(v).is_dir()}
        self.pairs: Dict[str, Pair] = {}
        for i, row in enumerate(entries):
            sample_dir = Path(row["rir_path"]).parent.parent
            rel = sample_dir.relative_to(root).as_posix()
            room, mic, src = rel.split("/")[-3:]
            tw = {}
            for name, troot in self.twin_roots.items():
                p = EB.latest_rir_wav(troot / rel)
                tw[name] = str(p) if p else None
            self.pairs[rel] = Pair(rel, room, mic, src, i, row, tw)

    def rooms(self) -> List[str]:
        return sorted({p.room for p in self.pairs.values()})

    def mics(self, room: str) -> List[str]:
        return sorted({p.mic for p in self.pairs.values() if p.room == room})

    def srcs(self, room: str, mic: str) -> List[str]:
        return sorted({p.src for p in self.pairs.values() if p.room == room and p.mic == mic})


# ---------------------------------------------------------------------------
# Model wrapper (same clip construction and forward pass as eval_but.run)
# ---------------------------------------------------------------------------
class Predictor:
    def __init__(self, args, entries: List[dict]):
        import toml
        import torch

        self.torch = torch
        self.mock = bool(args.mock)
        cfg_path = Path(args.config)
        if not cfg_path.is_absolute():
            cfg_path = PROJECT / cfg_path
        config = toml.load(cfg_path.as_posix())
        model_args = config["model"]["args"]
        dl_args = config["dataloader"]["args"]
        self.sr = int(config["acoustic"]["args"].get("sr", 16000))
        self.num_angles = int(model_args.get("num_angles", 181))
        self.max_rad_value = float(model_args.get("max_rad_value", dl_args.get("max_rad_value", 6.0)))
        self.rad_resolution = float(model_args.get("rad_resolution", dl_args.get("rad_resolution", 0.1)))
        self.use_room_cond = bool(dl_args.get("use_room_conditioning", False))
        volume_mode = str(dl_args.get("volume_mode", "drop")).strip().lower()
        self.clips = int(args.clips)
        self.batch_size = int(args.batch_size)
        self.device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

        def _read_list(p):
            p = Path(p)
            if not p.is_absolute():
                p = PROJECT / p
            import os
            with open(p, encoding="utf-8") as f:
                return [os.path.normpath(l.strip()) for l in f if l.strip()]

        speech = _read_list(args.speech_txt)
        noise = _read_list(args.noise_txt) if args.noise_txt else []
        self.ds = EB.ButRirDataset(
            entries=copy.deepcopy(entries), speech_paths=speech, noise_paths=noise,
            clips_per_rir=self.clips, seq_len=float(args.seq_len), sr=self.sr,
            snr_range=(float(args.snr), float(args.snr)), noisy_proportion=1.0 if noise else 0.0,
            num_angles=self.num_angles, max_rad_value=self.max_rad_value, rad_resolution=self.rad_resolution,
            seed=int(args.seed), estimate_rt60=False, film_mode="normal", volume_mode=volume_mode,
            volume_constant=float(dl_args.get("volume_constant", 0.5)),
            volume_shuffle_seed=int(dl_args.get("volume_shuffle_seed", args.seed)),
        )
        if not self.mock:
            from trainer_inferencer.utils import initialize_module
            self.model = EB._load_model(config, Path(args.ckpt), self.device)
            self.tf = initialize_module(config["acoustic"]["path"], config["acoustic"]["args"])

    def predict(self, rir_idx: int, wav_path: str) -> dict:
        torch = self.torch
        entry = self.ds.entries[rir_idx]
        orig = entry["rir_path"]
        entry["rir_path"] = wav_path
        try:
            items = [self.ds[rir_idx * self.clips + c] for c in range(self.clips)]
        finally:
            entry["rir_path"] = orig
        x = torch.stack([it[0] for it in items])          # [B, 1, T]
        rp = torch.stack([it[3] for it in items])         # [B, 7]
        gt_angle, gt_radius = float(items[0][5]), float(items[0][6])
        ang_post, rad_post = [], []
        with torch.inference_mode():
            for s in range(0, len(items), self.batch_size):
                xb = x[s:s + self.batch_size].to(self.device)
                rb = rp[s:s + self.batch_size].to(self.device) if self.use_room_cond else None
                if self.mock:
                    al, rl = self._mock_logits(xb, gt_angle, gt_radius)
                else:
                    feat = self.tf.preprocess(self.tf.stft(xb, output_type="complex"))
                    out = self.model(feat, room_params=rb)
                    al, rl = out[3], out[4]
                ang_post.append(torch.softmax(al.float(), dim=1).cpu())
                rad_post.append(torch.softmax(rl.float(), dim=1).cpu())
        ang_post = torch.cat(ang_post).numpy()
        rad_post = torch.cat(rad_post).numpy()
        pred_angle = np.array([EB.class_to_angle(int(k)) for k in ang_post.argmax(1)])
        pred_radius = np.array([EB.class_to_radius(int(k), self.rad_resolution) for k in rad_post.argmax(1)])
        return dict(gt_angle=gt_angle, gt_radius=gt_radius, pred_angle=pred_angle, pred_radius=pred_radius,
                    angle_post=ang_post.mean(0), radius_post=rad_post.mean(0),
                    clip_idx=list(range(self.clips)))

    def _mock_logits(self, xb, gt_angle, gt_radius):
        """UI testing only: random predictions around the truth. Clearly not the model."""
        torch = self.torch
        g = torch.Generator().manual_seed(int(xb.abs().sum().item() * 1e3) % (2 ** 31))
        B = xb.shape[0]
        centers = gt_angle + 15 * torch.randn(B, generator=g)
        ang = torch.arange(self.num_angles).float()
        al = -((ang[None, :] - centers[:, None]) ** 2) / (2 * 10.0 ** 2)
        nrad = int(self.max_rad_value / self.rad_resolution) + 1
        rad = torch.arange(nrad).float() * self.rad_resolution
        rl = -((rad[None, :] - gt_radius) ** 2) / (2 * 0.5 ** 2)
        return al, rl


def summarize(res: dict) -> dict:
    p, t = res["pred_angle"], res["gt_angle"]
    raw = np.abs(p - t)
    fold = np.minimum(raw, np.abs(p - (180.0 - t)))
    dist = np.abs(res["pred_radius"] - res["gt_radius"])
    edge = np.mean((p <= 10) | (p >= 170))
    return {
        "median_pred_angle": float(np.median(p)),
        "angle_MAE_raw": float(raw.mean()),
        "angle_MAE_folded": float(fold.mean()),
        "median_pred_dist_m": float(np.median(res["pred_radius"])),
        "dist_MAE_m": float(dist.mean()),
        "edge_fraction_clips": float(edge),
    }


# ---------------------------------------------------------------------------
# Session: one loaded pair
# ---------------------------------------------------------------------------
class Session:
    def __init__(self, args):
        self.args = args
        twin_roots = {}
        for spec in args.twin_root:
            name, _, path = spec.partition("=")
            twin_roots[name if path else Path(name).name] = path or name
        import toml
        cfg_path = Path(args.config)
        if not cfg_path.is_absolute():
            cfg_path = PROJECT / cfg_path
        cfg = toml.load(cfg_path.as_posix())
        margs, dargs = cfg["model"]["args"], cfg["dataloader"]["args"]
        max_rad = float(margs.get("max_rad_value", dargs.get("max_rad_value", 6.0)))
        self.index = DataIndex(args.measured_root, twin_roots, max_rad)
        self.pred = Predictor(args, self.index.entries)
        self.sr = self.pred.sr
        self.tmp = Path(tempfile.mkdtemp(prefix="rir_editor_"))
        self.reference = self._load_reference(args.reference_csv) if args.reference_csv else None

    @staticmethod
    def _load_reference(path: str) -> Dict[str, Dict[int, float]]:
        import csv
        ref: Dict[str, Dict[int, float]] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = "/".join(Path(r["rir_path"]).parts[-5:-2])
                ref.setdefault(key, {})[int(r["clip_idx"])] = float(r["pred_angle_deg"])
        return ref

    def load(self, rel: str, twin_name: Optional[str]) -> dict:
        p = self.index.pairs[rel]
        meas = EB._load_mono_resampled(p.row["rir_path"], self.sr).numpy().astype(np.float64)
        meas /= np.abs(meas).max()
        t0 = direct_index(meas, self.sr)
        twin_al, shift, twin_path = None, 0, None
        if twin_name and p.twin_wavs.get(twin_name):
            twin_path = p.twin_wavs[twin_name]
            tw = EB._load_mono_resampled(twin_path, self.sr).numpy().astype(np.float64)
            tw /= np.abs(tw).max()
            twin_al, shift = align_twin(meas, tw, self.sr)
        r = p.row
        room = [float(r["room_sz_x"]), float(r["room_sz_y"]), float(r["room_sz_z"])]
        src = [float(r["source_x"]), float(r["source_y"]), float(r["source_z"])]
        mic = [float(r["mic_x"]), float(r["mic_y"]), float(r["mic_z"])]
        images = image_arrivals(room, src, mic, self.args.c, 0.060)
        return dict(rel=rel, rir_idx=p.rir_idx, meas=meas, t0=t0, twin=twin_al, twin_shift=shift,
                    twin_name=twin_name, twin_path=twin_path, meas_path=p.row["rir_path"], images=images,
                    room=room, src=src, mic=mic, gt_angle=float(r["angle_deg"]), gt_radius=float(r["radius_m"]),
                    rt60=float(r["rt60"]), edited=meas.copy(), edits=[])

    def evaluate(self, st: dict, include_twin: bool = True) -> Dict[str, dict]:
        versions = {"measured": st["meas_path"]}
        ed_path = self.tmp / "edited.wav"
        sf.write(str(ed_path), st["edited"].astype(np.float32), self.sr, subtype="FLOAT")
        versions["edited"] = str(ed_path)
        if include_twin and st.get("twin_path"):
            versions[f"twin ({st['twin_name']})"] = st["twin_path"]
        out = {}
        for name, path in versions.items():
            res = self.pred.predict(st["rir_idx"], path)
            res["summary"] = summarize(res)
            out[name] = res
        if self.reference is not None:
            ref = self.reference.get(st["rel"])
            if ref:
                mine = out["measured"]["pred_angle"]
                same = all(abs(ref.get(c, float("nan")) - mine[c]) < 1e-6 for c in range(len(mine)))
                out["_reference_match"] = {"clips_in_reference": len(ref), "identical": bool(same)}
            else:
                out["_reference_match"] = {"clips_in_reference": 0, "identical": None}
        return out

    def save(self, st: dict, results: Optional[dict]) -> Path:
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        d = Path(self.args.out_dir) / f"{st['rel'].replace('/', '_')}_{stamp}"
        d.mkdir(parents=True, exist_ok=True)
        sf.write(str(d / "edited.wav"), st["edited"].astype(np.float32), self.sr, subtype="FLOAT")
        payload = {
            "pair": st["rel"], "rir_idx": st["rir_idx"], "measured_path": st["meas_path"],
            "twin": st.get("twin_name"), "twin_path": st.get("twin_path"), "twin_shift_samples": st.get("twin_shift"),
            "gt_angle_deg": st["gt_angle"], "gt_radius_m": st["gt_radius"], "edits": st["edits"],
            "protocol": {k: getattr(self.args, k) for k in ("ckpt", "config", "clips", "seq_len", "snr", "seed",
                                                         "speech_txt", "noise_txt", "c")},
            "mock_model": bool(self.args.mock),
        }
        if results:
            payload["results"] = {
                k: ({"summary": v["summary"], "pred_angle": v["pred_angle"].tolist(),
                     "pred_radius": v["pred_radius"].tolist()} if "summary" in v else v)
                for k, v in results.items()
            }
        (d / "edit.json").write_text(json.dumps(payload, indent=2))
        return d


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def waveform_figure(st: dict, sr: int, peaks: List[dict], xmax_ms: float = 60.0):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    t = (np.arange(len(st["meas"])) - st["t0"]) / sr * 1e3
    m = (t >= -2) & (t <= xmax_ms)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Amplitude (relative to the direct sound)",
                                        "Envelope, dB re direct sound"))
    a0 = abs(st["meas"][st["t0"]])
    traces = [("measured", st["meas"], "#4a4a4a", None)]
    if st.get("edits"):
        traces.append(("edited", st["edited"], "#c0392b", None))
    if st.get("twin") is not None:
        traces.append((f"twin ({st['twin_name']})", st["twin"], "#2e86c1", "dot"))
    for name, h, col, dash in traces:
        fig.add_trace(go.Scatter(x=t[m], y=h[m] / a0, name=name, line=dict(color=col, width=1, dash=dash),
                                 legendgroup=name), row=1, col=1)
        env = 20 * np.log10(np.abs(hilbert(h))[m] / a0 + 1e-6)
        fig.add_trace(go.Scatter(x=t[m], y=env, name=name, showlegend=False,
                                 line=dict(color=col, width=1, dash=dash), legendgroup=name), row=2, col=1)
    for im in st["images"]:
        if im["delay_ms"] > xmax_ms:
            continue
        if im["order"] == 1:
            fig.add_vline(x=im["delay_ms"], line=dict(color="#7d3c98", width=1, dash="dash"),
                          annotation_text=im["label"], annotation_position="top", row=1, col=1)
    mo = int(st.get("max_order", 2))
    hi = [im for im in st["images"] if 1 < im["order"] <= mo and im["delay_ms"] <= xmax_ms]
    if hi:
        fig.add_trace(go.Scatter(x=[im["delay_ms"] for im in hi], y=[-58] * len(hi), mode="markers",
                                 marker=dict(symbol="line-ns-open", size=10, color="#7d3c98"),
                                 name=f"images of order 2-{mo}", text=[im["label"] for im in hi]), row=2, col=1)
    if peaks:
        ok = [p for p in peaks if p["explained"]]
        bad = [p for p in peaks if not p["explained"]]
        for grp, sym, col, name in ((ok, "circle-open", "#27ae60", "peak, image within tolerance"),
                                   (bad, "x", "#e67e22", "peak, no image within tolerance")):
            if grp:
                fig.add_trace(go.Scatter(
                    x=[p["t_ms"] for p in grp], y=[10 ** (p["amp_dB_re_direct"] / 20) for p in grp],
                    mode="markers+text", text=[str(p["#"]) for p in grp], textposition="top center",
                    marker=dict(symbol=sym, size=9, color=col), name=name), row=1, col=1)
    fig.update_yaxes(range=[-60, 3], row=2, col=1)
    fig.update_xaxes(title_text="ms after the direct sound", row=2, col=1)
    fig.update_layout(height=620, margin=dict(l=40, r=20, t=40, b=40), legend=dict(orientation="h", y=-0.12))
    return fig


def posterior_figure(results: Dict[str, dict]):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Angle: mean posterior over clips",
                                                        "Distance: mean posterior over clips"))
    cols = {"measured": "#4a4a4a", "edited": "#c0392b"}
    gt_a = gt_r = None
    for name, r in results.items():
        if name.startswith("_"):
            continue
        col = cols.get(name, "#2e86c1")
        fig.add_trace(go.Scatter(x=np.arange(len(r["angle_post"])), y=r["angle_post"], name=name,
                                 line=dict(color=col)), row=1, col=1)
        rr = np.arange(len(r["radius_post"])) * 0.25
        fig.add_trace(go.Scatter(x=rr, y=r["radius_post"], name=name, showlegend=False,
                                 line=dict(color=col)), row=1, col=2)
        gt_a, gt_r = r["gt_angle"], r["gt_radius"]
    if gt_a is not None:
        fig.add_vline(x=gt_a, line=dict(color="green", dash="dash"), annotation_text="true", row=1, col=1)
        fig.add_vline(x=180 - gt_a, line=dict(color="gray", dash="dot"), annotation_text="mirror", row=1, col=1)
        fig.add_vline(x=gt_r, line=dict(color="green", dash="dash"), annotation_text="true", row=1, col=2)
    fig.update_xaxes(title_text="degrees", row=1, col=1)
    fig.update_xaxes(title_text="metres", row=1, col=2)
    fig.update_layout(height=360, margin=dict(l=40, r=20, t=40, b=40))
    return fig


def spectrum_figure(st: dict, sr: int):
    import plotly.graph_objects as go

    fig = go.Figure()
    for name, h, col, dash in (("measured", st["meas"], "#4a4a4a", None),
                               ("edited", st["edited"], "#c0392b", None),
                               (f"twin ({st.get('twin_name')})", st.get("twin"), "#2e86c1", "dot")):
        if h is None or (name == "edited" and not st.get("edits")):
            continue
        f, X = early_spectrum(h, sr, st["t0"])
        fig.add_trace(go.Scatter(x=f, y=X, name=name, line=dict(color=col, dash=dash)))
    fig.update_xaxes(type="log", title_text="Hz", range=[np.log10(60), np.log10(sr / 2)])
    fig.update_yaxes(title_text="dB (first 50 ms, 1/6-octave smoothed)")
    fig.update_layout(height=320, margin=dict(l=40, r=20, t=30, b=40))
    return fig


def results_table(results: Dict[str, dict]):
    rows = []
    for name, r in results.items():
        if name.startswith("_"):
            continue
        s = r["summary"]
        rows.append([name, round(s["median_pred_angle"], 1), round(s["angle_MAE_raw"], 2),
                     round(s["angle_MAE_folded"], 2), round(s["median_pred_dist_m"], 2),
                     round(s["dist_MAE_m"], 3), round(s["edge_fraction_clips"], 2)])
    return rows


RESULT_HEADERS = ["version", "median pred angle (deg)", "angle MAE raw", "angle MAE folded",
                  "median pred dist (m)", "dist MAE (m)", "edge fraction (clips)"]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_ui(sess: Session):
    import gradio as gr

    idx = sess.index
    sr = sess.sr
    twin_names = list(idx.twin_roots.keys())
    rooms = idx.rooms()

    def info_md(st):
        if not st:
            return ""
        first = [im for im in st["images"] if im["order"] == 1]
        fo = ", ".join(f"{im['label']} {im['delay_ms']:.2f} ms" for im in first)
        lines = [
            f"**{st['rel']}**  (dataset index {st['rir_idx']})",
            f"True angle **{st['gt_angle']:.1f}°** (mirror {180 - st['gt_angle']:.1f}°), "
            f"distance **{st['gt_radius']:.2f} m**, RT60 metadata {st['rt60']:.2f} s",
            f"Room {st['room'][0]:.2f} × {st['room'][1]:.2f} × {st['room'][2]:.2f} m; "
            f"mic ({st['mic'][0]:.2f}, {st['mic'][1]:.2f}, {st['mic'][2]:.2f}); "
            f"source ({st['src'][0]:.2f}, {st['src'][1]:.2f}, {st['src'][2]:.2f})",
            f"First-order reflections after the direct sound: {fo}",
            f"Twin: {st.get('twin_name') or 'none'}"
            + (f" (shifted by {st['twin_shift']} samples to align direct sounds)" if st.get("twin") is not None else ""),
        ]
        if sess.args.mock:
            lines.append("**MOCK MODEL: predictions are random, for UI testing only.**")
        return "\n\n".join(lines)

    def on_room(room):
        mics = idx.mics(room)
        return gr.update(choices=mics, value=mics[0] if mics else None)

    def on_mic(room, mic):
        srcs = idx.srcs(room, mic)
        return gr.update(choices=srcs, value=srcs[0] if srcs else None)

    def do_peaks(st, prom, tol, order):
        peaks = detect_peaks(st["meas"], sr, st["t0"], 50.0, float(prom) / 100.0, st["images"],
                             float(tol), st.get("twin"), int(order))
        st["peaks"] = peaks
        st["max_order"] = int(order)
        return [[p[c] for c in PEAK_COLUMNS] for p in peaks]

    def on_load(room, mic, src, twin, prom, tol, order):
        rel = f"{room}/{mic}/{src}"
        if rel not in idx.pairs:
            raise gr.Error(f"no pair {rel}")
        st = sess.load(rel, twin)
        peaks = do_peaks(st, prom, tol, order)
        empty = [["", None, None, None, None]]
        return (st, info_md(st), waveform_figure(st, sr, st["peaks"]), peaks, empty,
                spectrum_figure(st, sr), None, None, "")

    def on_redetect(st, prom, tol, order):
        if not st:
            raise gr.Error("load a pair first")
        peaks = do_peaks(st, prom, tol, order)
        return st, waveform_figure(st, sr, st["peaks"]), peaks

    def on_add_unexplained(st, edits_df, gain, halfw, upto):
        if not st:
            raise gr.Error("load a pair first")
        rows = [r for r in (edits_df.values.tolist() if hasattr(edits_df, "values") else (edits_df or []))
                if r and str(r[0]).strip()]
        for p in st.get("peaks", []):
            if not p["explained"] and p["t_ms"] <= float(upto):
                rows.append(["gain", round(p["t_ms"] - halfw, 3), round(p["t_ms"] + halfw, 3), float(gain), 0.25])
        return rows or [["", None, None, None, None]]

    def on_apply(st, edits_df):
        if not st:
            raise gr.Error("load a pair first")
        try:
            edits = parse_edits(edits_df)
            st["edited"] = apply_edits(st["meas"], st.get("twin"), edits, sr, st["t0"])
        except (ValueError, TypeError) as e:
            raise gr.Error(str(e))
        st["edits"] = edits
        return st, waveform_figure(st, sr, st.get("peaks", [])), spectrum_figure(st, sr)

    def on_eval(st, edits_df, include_twin):
        st, wf, sp = on_apply(st, edits_df)
        res = sess.evaluate(st, include_twin=bool(include_twin))
        st["results"] = res
        note = ""
        if "_reference_match" in res:
            rm = res["_reference_match"]
            note = ("Reference check: measured row " +
                    ("**identical** to the reference CSV" if rm["identical"] else
                     "**differs** from the reference CSV" if rm["identical"] is False else
                     "not found in the reference CSV") + ".")
        return st, wf, sp, results_table(res), posterior_figure(res), note

    def on_save(st):
        if not st:
            raise gr.Error("load a pair first")
        d = sess.save(st, st.get("results"))
        return f"Saved to `{d}`"

    with gr.Blocks(title="RIR peak editor") as demo:
        gr.Markdown("## RIR peak editor: measured dEchorate RIR against its twin")
        st = gr.State(None)
        with gr.Row():
            room_dd = gr.Dropdown(rooms, value=rooms[0] if rooms else None, label="Room configuration")
            m0 = idx.mics(rooms[0]) if rooms else []
            mic_dd = gr.Dropdown(m0, value=m0[0] if m0 else None, label="Microphone")
            s0 = idx.srcs(rooms[0], m0[0]) if m0 else []
            src_dd = gr.Dropdown(s0, value=s0[0] if s0 else None, label="Source")
            twin_dd = gr.Dropdown(twin_names, value=twin_names[0] if twin_names else None, label="Twin")
            load_btn = gr.Button("Load", variant="primary")
        info = gr.Markdown()
        wave = gr.Plot(label="Early response")
        with gr.Row():
            prom = gr.Number(5.0, label="Peak prominence (% of direct)")
            tol = gr.Number(0.25, label="Match tolerance (ms)")
            order = gr.Number(2, precision=0, label="Highest image order that explains a peak")
            redetect = gr.Button("Re-detect peaks")
        peaks_tbl = gr.Dataframe(headers=PEAK_COLUMNS, interactive=False, label="Peaks of the measured RIR (0.3–50 ms)")
        gr.Markdown("**Edits** (times in ms after the direct sound). `gain`: multiply the region by gain_db. "
                    "`twin`: replace the region by the aligned twin. Fades are raised-cosine, outside the region.")
        edits_tbl = gr.Dataframe(headers=EDIT_COLUMNS, datatype=["str", "number", "number", "number", "number"],
                                 value=[["", None, None, None, None]], interactive=True, row_count=(1, "dynamic"),
                                 label="Edits")
        with gr.Row():
            add_gain = gr.Number(-20.0, label="Gain for 'add unexplained' (dB)")
            add_halfw = gr.Number(0.3, label="Half-width (ms)")
            add_upto = gr.Number(20.0, label="Only peaks up to (ms)")
            add_btn = gr.Button("Add unexplained peaks as edits")
            apply_btn = gr.Button("Apply (preview)")
        with gr.Row():
            include_twin = gr.Checkbox(True, label="Also evaluate the twin")
            eval_btn = gr.Button("Evaluate model", variant="primary")
            save_btn = gr.Button("Save edit and results")
        res_tbl = gr.Dataframe(headers=RESULT_HEADERS, interactive=False, label="Results (same speech and noise clips for every version)")
        ref_note = gr.Markdown()
        post = gr.Plot(label="Posteriors")
        spec = gr.Plot(label="Early spectrum")
        saved = gr.Markdown()

        room_dd.change(on_room, room_dd, mic_dd)
        mic_dd.change(on_mic, [room_dd, mic_dd], src_dd)
        load_btn.click(on_load, [room_dd, mic_dd, src_dd, twin_dd, prom, tol, order],
                       [st, info, wave, peaks_tbl, edits_tbl, spec, res_tbl, post, ref_note])
        redetect.click(on_redetect, [st, prom, tol, order], [st, wave, peaks_tbl])
        add_btn.click(on_add_unexplained, [st, edits_tbl, add_gain, add_halfw, add_upto], edits_tbl)
        apply_btn.click(on_apply, [st, edits_tbl], [st, wave, spec])
        eval_btn.click(on_eval, [st, edits_tbl, include_twin], [st, wave, spec, res_tbl, post, ref_note])
        save_btn.click(on_save, st, saved)
    return demo


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measured-root", default=DEFAULTS["measured_root"])
    p.add_argument("--twin-root", action="append", default=None,
                   help="name=path; repeatable. Missing paths are ignored.")
    p.add_argument("--config", default=DEFAULTS["config"])
    p.add_argument("--ckpt", default=DEFAULTS["ckpt"])
    p.add_argument("--speech-txt", default=DEFAULTS["speech_txt"])
    p.add_argument("--noise-txt", default=DEFAULTS["noise_txt"])
    p.add_argument("--clips", type=int, default=DEFAULTS["clips"])
    p.add_argument("--seq-len", type=float, default=DEFAULTS["seq_len"])
    p.add_argument("--snr", type=float, default=DEFAULTS["snr"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--c", type=float, default=DEFAULTS["c"], help="speed of sound, m/s")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out-dir", default=DEFAULTS["out_dir"])
    p.add_argument("--reference-csv", default=None,
                   help="per_entry_preds.csv of the standard measured evaluation; the app checks that its "
                        "'measured' predictions are identical")
    p.add_argument("--max-order", type=int, default=2, help="for --selftest: highest image order that explains a peak")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--mock", action="store_true", help="random predictions instead of the model (UI testing)")
    p.add_argument("--selftest", action="store_true", help="run one pair from the command line, no UI")
    p.add_argument("--pair", default=None, help="for --selftest: room/mic/source, e.g. dEchorate_011111/A0_M02/S1")
    p.add_argument("--twin", default=None, help="for --selftest: twin name")
    p.add_argument("--edit", action="append", default=[],
                   help="for --selftest: action,start_ms,end_ms,gain_db[,fade_ms]; repeatable")
    a = p.parse_args(argv)
    if a.twin_root is None:
        a.twin_root = list(DEFAULTS["twin_roots"])
    return a


def selftest(sess: Session, args) -> dict:
    rel = args.pair or next(iter(sess.index.pairs))
    twin = args.twin or (list(sess.index.twin_roots)[0] if sess.index.twin_roots else None)
    st = sess.load(rel, twin)
    st["peaks"] = detect_peaks(st["meas"], sess.sr, st["t0"], 50.0, 0.05, st["images"], 0.25, st.get("twin"),
                               args.max_order)
    print(f"pair {rel}  index {st['rir_idx']}  true angle {st['gt_angle']:.1f}  distance {st['gt_radius']:.2f} m")
    print(f"direct sound at sample {st['t0']}; twin '{twin}' shifted by {st['twin_shift']} samples")
    print(f"{len(st['images'])} image arrivals within 60 ms; {len(st['peaks'])} peaks, "
          f"{sum(not p['explained'] for p in st['peaks'])} without an image of order <= {args.max_order} within 0.25 ms")
    edits = parse_edits([e.split(",") for e in args.edit])
    st["edited"] = apply_edits(st["meas"], st.get("twin"), edits, sess.sr, st["t0"])
    st["edits"] = edits
    res = sess.evaluate(st)
    for row in results_table(res):
        print("  " + " | ".join(str(x) for x in row))
    if "_reference_match" in res:
        print("reference check:", res["_reference_match"])
    d = sess.save(st, res)
    print("saved", d)
    return res


def main(argv=None):
    args = parse_args(argv)
    sess = Session(args)
    if args.selftest:
        selftest(sess, args)
        return
    demo = build_ui(sess)
    demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
