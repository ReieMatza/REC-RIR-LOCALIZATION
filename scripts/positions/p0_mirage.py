#!/usr/bin/env python3
"""P0, MIRaGe (Bar-Ilan acoustic lab, 6 x 6 x 2.4 m; Cmejla et al., arXiv:1907.12421; data https://asap.ite.tul.cz/downloads/mirage/).

What is used (fetched by range requests from the raw WhiteNoise zips, /storage/reie/data/external/logs/mirage_fetch.py):
  - all 25 out-of-grid (OOG) positions and the grid centre vertex (x 240, y 180, z 160 mm; the grid's 24 x-values have no middle vertex,
    the 13th is taken), 6 arrays, T60 settings 100, 300, 600 ms;
  - the central microphone (offset 0) of each 5-microphone array only: the paper gives the offsets (-13, -5, 0, +5, +13 cm) but not which end is
    microphone 1, so only the centre microphone has a known position.
RIR estimation: the MIRaGe_Utils method for an ATF (getRTF with the input sound as reference; https://github.com/JarCme/MIRaGe_Utils):
  input sound circularly shifted by the per-position playback delay (Tools/delays_WN_<t60>.mat), microphone channel times its phase correction
  (Tools/phase_corrections.mat), both resampled 48 -> 16 kHz, least-squares time-domain estimator TDRTF (Toeplitz solve, Tikhonov 1e-5,
  causality delay 1024 samples, 7168 taps as in the paper's ATF experiment); the first 1024 samples (the estimator's causality delay) are dropped.
Geometry (cm, room frame of the paper's Fig. 1, origin at a room corner):
  - grid centre (154.5, 221, 115) and corner points from MIRaGe_Utils Dialogs/OOG_dialog.m; the grid is rotated by theta = -57.1 deg
    (prepare_OOG); the loudspeaker faces the grid's +y axis, rotated: (0.840, 0.543);
  - OOG positions 1-9 from prepare_OOG; 10-25 from its wall list; height 115 cm for all (paper: "the OOG positions were positioned at the same
    height of 115 cm"; the dialog code draws 10-25 at 100 cm);
  - arrays 1-3 at 1, 2, 3 m from the grid centre along the facing direction, arrays 4-6 at the same distances at -45 deg (paper Sec. II-A),
    height 115 cm; this reproduces the paper's Fig. 1.
RT60: the annotated setting (0.1, 0.3, 0.6 s); B1 clamps (RT60 0.1 -> 0.2 s, height 2.4 -> 2.5 m) in p0_common.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio
import soundfile as sf
from scipy.linalg import solve_toeplitz
from scipy.signal import fftconvolve, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0_common import TREES, write  # noqa: E402

M = Path("/storage/reie/data/external/mirage")
DB = M / "MIRaGe/DB"
ROOM = (6.0, 6.0, 2.4)
CPS = np.array([154.5, 221.0, 115.0])
CORNER = np.array([182.0, 211.5])
NPA = np.array([24, 19, 9])
D_CAUSAL, N_TAPS, REG = 1024, 7168, 1e-5


def geometry():
    gs = np.array([2 * (NPA[0] - 1), 2 * (NPA[1] - 1)])  # 46 x 36 cm
    b, a = gs / 2, CORNER - CPS[:2]
    th = -(math.atan(b[1] / b[0]) - math.atan(a[1] / a[0]))
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    gx = [CPS[0] - gs[0] / 2 - 5, CPS[0] - gs[0] / 2 - 10, CPS[0] - gs[0] / 2 - 20, CPS[0] + gs[0] / 2 + 5, CPS[0] + gs[0] / 2 + 10, CPS[0] + gs[0] / 2 + 20, CPS[0], CPS[0], CPS[0]]
    gy = [CPS[1]] * 6 + [CPS[1] + gs[1] / 2 + 5, CPS[1] + gs[1] / 2 + 10, CPS[1] + gs[1] / 2 + 20]
    v = R @ (np.array([gx, gy]) - CPS[:2, None]) + CPS[:2, None]
    wx = [100, 100, 100, 100, 100, 200, 300, 400, 500, 500, 500, 500, 500, 400, 300, 200]
    wy = [100, 200, 300, 400, 500, 500, 500, 500, 500, 400, 300, 200, 100, 100, 100, 100]
    src = {f"OOG{i + 1:02d}": np.array([v[0, i], v[1, i], 115.0]) / 100 for i in range(9)}
    src.update({f"OOG{i + 10:02d}": np.array([wx[i], wy[i], 115.0]) / 100 for i in range(16)})
    # grid centre vertex (240, 180, 160) mm in grid coordinates; the grid centre (230, 180, 160) mm is CPS
    off = R @ np.array([(240 - 230) / 10, 0.0])
    src["GRIDC"] = np.array([CPS[0] + off[0], CPS[1] + off[1], 115.0]) / 100
    face = R @ np.array([0.0, 1.0])
    r45 = np.array([[math.cos(-math.pi / 4), -math.sin(-math.pi / 4)], [math.sin(-math.pi / 4), math.cos(-math.pi / 4)]]) @ face
    mics = {}
    for i, dist in enumerate((1.0, 2.0, 3.0)):
        mics[f"A{i + 1}M3"] = np.array([*(CPS[:2] / 100 + dist * face), 1.15])
        mics[f"A{i + 4}M3"] = np.array([*(CPS[:2] / 100 + dist * r45), 1.15])
    return src, mics, math.degrees(th), face, r45


def tdrtf(xl, xr, n=N_TAPS, delay=D_CAUSAL, reg=REG):
    xr = np.concatenate([np.zeros(delay), xr[: len(xr) - delay]])
    nf = 1 << int(np.ceil(np.log2(len(xl) + n)))
    XL, XR = np.fft.rfft(xl, nf), np.fft.rfft(xr, nf)
    rxx = np.fft.irfft(XL * np.conj(XL), nf)[:n]
    rxy = np.fft.irfft(XR * np.conj(XL), nf)[:n]  # rxy[k] = sum_t xr[t + k] xl[t]
    rxx = rxx.copy(); rxx[0] += reg * rxx.max()
    return solve_toeplitz(rxx, rxy)


def delays(t60):
    with h5py.File(M / f"utils_Tools_delays_WN_{t60}.mat") as h:
        c, d = np.array(h["coords"]).T, np.array(h["delays"]).ravel()
    return {tuple(int(v) for v in r): int(x) for r, x in zip(c, d)}


def main():
    src, mics, th, face, r45 = geometry()
    phase = sio.loadmat(M / "utils_Tools_phase_corrections.mat")["phase_corrections"].ravel()
    rows = []
    for t60 in (100, 300, 600):
        dl = delays(t60)
        for name, pos in src.items():
            oog = name.startswith("OOG")
            folder = DB / f"WN_{t60}" / ("OOG" if oog else "Grid")
            stem = f"WN_t60-{t60}_pid-{int(name[3:])}" if oog else f"WN_t60-{t60}_x-240_y-180_z-160"
            key = (int(name[3:]), -1, -1) if oog else (240, 180, 160)
            u, fs = sf.read(str(folder / f"WN_t60-{t60}_{'OOG' if oog else 'Grid'}_input_sound.flac"), dtype="float64")
            u = np.roll(u, dl[key])
            for a in range(1, 7):
                x, fs2 = sf.read(str(folder / f"{a:02d}" / f"{stem}.flac"), dtype="float64")
                assert fs == fs2 == 48000
                idx = (a - 1) * 5 + 3
                xt = x[:, 2] * phase[idx - 1]
                ur = np.concatenate([u, np.zeros(max(0, len(xt) - len(u)))])[: len(xt)]
                g = tdrtf(resample_poly(ur, 1, 3), resample_poly(xt, 1, 3))[D_CAUSAL:]
                m = mics[f"A{a}M3"]
                dist = float(np.linalg.norm(m - pos))
                pk = int(np.argmax(np.abs(g)))
                write("mirage", f"MIRaGe_T{t60:03d}", f"A{a}M3", name, g, 16000, ROOM, m, pos, t60 / 1000, "MIRaGe setting (B&K measured nominal)", "mirage",
                      extra={"mic_index": idx, "delay_correction_samples_48k": dl[key], "peak_sample": pk, "tof_samples": dist / 343 * 16000, "dist_3d_m": dist})
                rows.append((t60, name, a, pk, dist / 343 * 16000))
        print("t60", t60, "done", flush=True)
    r = np.array([[x[3], x[4]] for x in rows])
    info = {"theta_deg": th, "facing": face.tolist(), "facing_m45": r45.tolist(), "mics": {k: v.tolist() for k, v in mics.items()}, "sources": {k: v.tolist() for k, v in src.items()},
            "n_rirs": len(rows), "peak_minus_tof_samples": {"median": float(np.median(r[:, 0] - r[:, 1])), "q05": float(np.quantile(r[:, 0] - r[:, 1], .05)), "q95": float(np.quantile(r[:, 0] - r[:, 1], .95))}}
    (TREES / "mirage" / "geometry.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("theta_deg", "facing", "n_rirs", "peak_minus_tof_samples")}, indent=1))


if __name__ == "__main__":
    main()
