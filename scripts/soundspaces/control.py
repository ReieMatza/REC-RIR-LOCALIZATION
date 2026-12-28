#!/usr/bin/env python3
"""SS1.3: 50 control RIRs, SoundSpaces (scattering 0, diffraction off) against their HT twins. Writes reports/soundspaces/SS1/{control.md,control.csv}.

Arrivals: the direct sound from the direct-only render, each first-order reflection from a render in which only that surface reflects (the same in
gpuRIR). In the full RIR several reflections overlap within 0.25 ms, so single arrivals cannot be read there. Time = maximum of |h| after 8x
interpolation, same estimator for both. An RIR fails if any of its 7 arrivals differs by more than 0.25 ms; gate: BLOCKED if > 10 % fail.
Early energy: direct = +-0.5 ms around the known direct time d/c; 0-5 ms = from +0.5 to 5 ms after it; 5-50 ms.
RT60: straight-line fit of the energy decay curve from -5 to -25 dB, times 3 (T20).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

REPO = Path(__file__).resolve().parents[2]
DATA, HT = Path("/storage/reie/data/soundspaces"), Path("/storage/reie/experiments/id-distill/stage1b/twins/HT")
REP = REPO / "reports/soundspaces/SS1"
FS, C, TOL = 16000, 343.0, .25
SURF = ("x min", "x max", "y min", "y max", "z min", "z max")


def arrival(h):
    return np.abs(resample_poly(h, 8, 1)).argmax() / (8 * FS) * 1e3


def early(h, t0, hp=False):
    """Energies relative to the direct sound (dB); t0 = direct time in samples."""
    if hp:
        h = sosfiltfilt(butter(6, 4000, "high", fs=FS, output="sos"), h)
    i = lambda ms: int(round(t0 + ms * FS / 1e3))  # noqa: E731
    e = lambda a, b: float((h[max(0, i(a)):max(0, i(b))] ** 2).sum())  # noqa: E731
    d = e(-.5, .5)
    return 10 * np.log10(e(.5, 5) / d), 10 * np.log10(e(5, 50) / d)


def edc(h):
    c = np.cumsum((h ** 2)[::-1])[::-1]
    return 10 * np.log10(np.maximum(c / c[0], 1e-12))


def t20(h, t0):
    e = edc(h[int(max(0, t0 - 8)):]); a, b = np.argmax(e <= -5), np.argmax(e <= -25)
    p = np.polyfit(np.arange(a, b) / FS, e[a:b], 1)
    return -60 / p[0]


def images(r, n=48):
    """Energy decay of the shoebox with energies of the image sources added (no interference), per 16 kHz sample; same length as the twin."""
    ax = []
    for a, x in enumerate("xyz"):
        L, s, m, b0, b1 = getattr(r, "L" + x), getattr(r, "s" + x), getattr(r, "m" + x), getattr(r, f"beta{2 * a}"), getattr(r, f"beta{2 * a + 1}")
        k = np.arange(-n, n + 1)
        ax.append((np.r_[2 * k * L + s - m, 2 * k * L - s - m] ** 2, np.r_[np.abs(b0 * b1) ** (2 * np.abs(k)), (b0 ** 2.) ** np.abs(k - 1) * (b1 ** 2.) ** np.abs(k)]))
    d2 = ax[0][0][:, None, None] + ax[1][0][None, :, None] + ax[2][0][None, None, :]
    e = ax[0][1][:, None, None] * ax[1][1][None, :, None] * ax[2][1][None, None, :] / d2
    i = (np.sqrt(d2) / C * FS).astype(int); ok = i < r.n_twin
    return np.bincount(i[ok], e[ok], minlength=int(r.n_twin))


def main(root="s00"):
    REP.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(DATA / "geometry.csv"); g = g[g.control]
    G, R = dict(np.load(DATA / "control/gpurir_surfaces.npz")), np.load(DATA / "control/rlr_surfaces.npz")
    for k in G:  # gpuRIR with one reflecting surface still contains the direct sound: remove it
        if not k.endswith("|direct"):
            G[k] = G[k] - G[k.split("|")[0] + "|direct"]
    rows = []
    for r in g.itertuples():
        s, m = np.array([r.sx, r.sy, r.sz]), np.array([r.mx, r.my, r.mz])
        t0 = np.linalg.norm(s - m) / C * FS
        a, b = sf.read(HT / r.rel / "RIR/twin.wav")[0], sf.read(DATA / root / r.rel / "RIR/twin.wav")[0]
        row = dict(rel=r.rel, RT60=r.RT60)
        for k in ("direct", *range(6)):
            row[f"dt_{k}"] = arrival(R[f"{r.rel}|{k}"]) - arrival(G[f"{r.rel}|{k}"])
            if k != "direct":  # level of the single reflection relative to the direct sound, against gpuRIR (dB)
                q = lambda z, c: 10 * np.log10((z[f"{r.rel}|{k}"] ** 2).sum() * c / (z[f"{r.rel}|direct"] ** 2).sum())  # noqa: E731,B023
                row[f"dL_{k}"] = q(R, 1 / np.pi) - q(G, 1.) if (G[f"{r.rel}|{k}"] != 0).any() else np.nan
        row["max_dt"] = max(abs(row[f"dt_{k}"]) for k in ("direct", *range(6)))
        for lab, h in (("twin", a), ("ss", b)):
            row[f"{lab}_T20"] = t20(h, t0)
            row[f"{lab}_e5"], row[f"{lab}_e50"] = early(h, t0)
            row[f"{lab}_hf5"], row[f"{lab}_hf50"] = early(h, t0, True)
        n0 = int(t0) - 8; ea, eb = edc(a[n0:]), edc(b[n0:]); ei = edc(np.sqrt(images(r))[n0:]); row["img_T20"] = t20(np.sqrt(images(r)), t0)
        hp = lambda h: sosfiltfilt(butter(4, 1000, "high", fs=FS, output="sos"), h)  # noqa: E731
        row["twin_T20hp"], row["ss_T20hp"] = t20(hp(a), t0), t20(hp(b), t0)
        for ms in (20, 50, 100):
            i = int(ms * FS / 1e3); row[f"edc{ms}"] = eb[i] - ea[i] if ea[i] > -40 else np.nan; row[f"edci{ms}"] = eb[i] - ei[i] if ei[i] > -40 else np.nan
        rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(REP / "control.csv", index=False, float_format="%.4f")
    fail = int((d.max_dt > TOL).sum())
    o = [f"Gate: {fail} of {len(d)} RIRs have a direct or first-order arrival off by more than {TOL} ms (limit 10 %): **{'BLOCKED' if fail > .1 * len(d) else 'PASS'}**.\n",
         "| arrival | median difference (ms) | largest abs. difference (ms) | median level difference (dB) | 5-95 % (dB) |", "|---|---|---|---|---|"]
    for k, n in (("direct", "direct"), *enumerate(SURF)):
        x = d[f"dt_{k}"]; l = "– | –" if k == "direct" else f"{d[f'dL_{k}'].median():+.1f} | {d[f'dL_{k}'].quantile(.05):+.1f} to {d[f'dL_{k}'].quantile(.95):+.1f}"
        o.append(f"| {n} | {x.median():+.3f} | {x.abs().max():.3f} | {l} |")
    o += ["", "| quantity | HT twin, median | SoundSpaces, median | difference, median | 5-95 % |", "|---|---|---|---|---|"]
    for n, k, f in (("RT60 from T20 (s)", "T20", ".3f"), ("energy 0.5-5 ms re direct (dB)", "e5", ".1f"), ("energy 5-50 ms re direct (dB)", "e50", ".1f"),
                    ("same, above 4 kHz: 0.5-5 ms (dB)", "hf5", ".1f"), ("same, above 4 kHz: 5-50 ms (dB)", "hf50", ".1f")):
        q = d[f"ss_{k}"] - d[f"twin_{k}"]
        o.append(f"| {n} | {d[f'twin_{k}'].median():{f}} | {d[f'ss_{k}'].median():{f}} | {q.median():+{f}} | {q.quantile(.05):+{f}} to {q.quantile(.95):+{f}} |")
    for ms in (20, 50, 100):
        q = d[f"edc{ms}"].dropna(); o.append(f"| decay curve at {ms} ms, SoundSpaces - twin (dB, n = {len(q)}) | – | – | {q.median():+.1f} | {q.quantile(.05):+.1f} to {q.quantile(.95):+.1f} |")
        q = d[f"edci{ms}"].dropna(); o.append(f"| decay curve at {ms} ms, SoundSpaces - image energies (dB, n = {len(q)}) | – | – | {q.median():+.1f} | {q.quantile(.05):+.1f} to {q.quantile(.95):+.1f} |")
    q = d.ss_T20 - d.img_T20
    o += [f"| RT60 against the image energies (s) | {d.img_T20.median():.3f} (images) | {d.ss_T20.median():.3f} | {q.median():+.3f} | {q.quantile(.05):+.3f} to {q.quantile(.95):+.3f} |",
          f"| RT60 above 1 kHz (s) | {d.twin_T20hp.median():.3f} | {d.ss_T20hp.median():.3f} | {(d.ss_T20hp - d.twin_T20hp).median():+.3f} | {(d.ss_T20hp - d.twin_T20hp).quantile(.05):+.3f} to {(d.ss_T20hp - d.twin_T20hp).quantile(.95):+.3f} |"]
    (REP / "control.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__":
    main(*sys.argv[1:])
