"""P0 (reports/positions/EXPERIMENTS_POSITIONS.md): shared writer of the rotated trees.

Each measured RIR becomes /storage/reie/data/external-trees/<dataset>/<room>/<mic>/<source>/{rotated_metadata.json, RIR/rir.wav}, in the format of
the BUT and dEchorate trees (scripts/twin_adapt/build_but_all.py, scripts/prepare_dechorate_arr01.py), so that the phase-1 pipeline
(gen_dechorate_twin_rirs.py, build_pair_files.py, eval_but) reads it unchanged:
  - the microphone's nearest plan wall is rotated to y = 0 with prepare_dechorate_arr01.rotate_to_y0 (proper rotations only);
  - B1 clamps in `rotated`: room height = max(height, 2.5 m), RT60 = max(RT60, 0.2 s); the unclamped values are kept in `p0`;
  - the measured RIR is resampled to 16 kHz, peak-normalised and stored as float32 wav (at most 2 s);
  - scenario.src_type groups the pairs for the 2 ms rule's median (one recording chain).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.prepare_dechorate_arr01 import _resample, rotate_to_y0  # noqa: E402

TREES = Path("/storage/reie/data/external-trees")
FS = 16000
MAX_S = 2.0


def write(dataset, room, mic, src, rir, fs, L, m, s, rt60, rt60_source, src_type, extra=None, version=""):
    Lx, Ly, Lz = map(float, L)
    mx, my, mz = map(float, m)
    sx, sy, sz = map(float, s)
    d = {"y0": my, "x0": mx, "xL": Lx - mx, "yL": Ly - my}
    wall = min(d, key=d.get)
    rmx, rmy, rmz, rsx, rsy, rsz, X, Y, label, deg = rotate_to_y0(mx, my, mz, sx, sy, sz, wall, Lx, Ly)
    x = _resample(np.asarray(rir, dtype=np.float64).ravel(), int(fs), FS)[: int(MAX_S * FS)]
    x = x / max(float(np.max(np.abs(x))), 1e-12)
    out = TREES / dataset / room / mic / src
    (out / "RIR").mkdir(parents=True, exist_ok=True)
    sf.write(str(out / "RIR" / f"rir{version}.wav"), x.astype(np.float32), FS, subtype="FLOAT")
    Lz_c, rt_c = max(Lz, 2.5), max(float(rt60), 0.2)
    meta = {"dataset": dataset, "rotation": {"nearest_wall": wall, "label": label, "degrees": deg},
            "original": {"room": {"width": Lx, "depth": Ly, "height": Lz, "volume": Lx * Ly * Lz}, "source": {"width": sx, "depth": sy, "height": sz},
                         "mic": {"width": mx, "depth": my, "height": mz}},
            "rotated": {"RT60": rt_c, "RT60_source": rt60_source, "room_sz_x": X, "room_sz_y": Y, "room_sz_z": Lz_c, "volume": X * Y * Lz_c,
                        "source_x": rsx, "source_y": rsy, "source_z": rsz, "mic_x": rmx, "mic_y": rmy, "mic_z": rmz},
            "scenario": {"room": room, "microphone": mic, "speaker": src, "src_type": src_type},
            "p0": {"RT60_annotated_or_estimated": float(rt60), "room_height_true": Lz, "clamped_height": Lz < 2.5, "clamped_rt60": float(rt60) < 0.2,
                   "fs_original": int(fs), "n_samples_16k": int(len(x)), **(extra or {})}}
    (out / "rotated_metadata.json").write_text(json.dumps(meta, indent=1))
    return out
