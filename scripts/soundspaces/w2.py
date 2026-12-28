#!/usr/bin/env python3
"""W2: same reflections, different waveform (project venv, CPU). Writes trees <DATA>/w2_{rebuild,v1,v2,v3,v4} for all 685 RIRs.

Rebuild: image sources of the HT shoebox, amplitude prod(-beta) / (4 pi d) (gpuRIR flips the sign at every bounce), gpuRIR's pulse sinc((t - d/c) fs) x Hann window of 8 ms total width, c = 343 m/s.
  The stored twin is peak-normalised, so the rebuild is scaled to it by least squares over 0-48 ms after the direct sound. From 48 to 50 ms after the direct
  sound a linear crossfade leads into the stored twin. Images arriving after 50 ms (up to 55 ms) are drawn as well, never changed, because their pulses begin 4 ms earlier.
Variants change only reflections arriving <= 50 ms (V4: <= 5 ms) after the direct sound; the direct sound's own pulse is never changed.
  One generator default_rng(31) runs over the RIRs in sorted order; per RIR it draws one sign per reflection (sorted by arrival; V4 uses V1's signs), then the bursts of V2,
  then the phases of V3.
  V2: 0.5 ms Hann window centred at the exact arrival (fractional), white Gaussian noise, scaled to the energy of the pulse it replaces.
  V3: segment 0.5-50 ms after the direct sound, so that the direct sound (+-0.5 ms) is untouched; same magnitude spectrum, uniform random phase; equal-power crossfades of
  2 ms inside both ends (the two signals are uncorrelated).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

DATA, HT = Path("/storage/reie/data/soundspaces"), Path("/storage/reie/experiments/id-distill/stage1b/twins/HT")
FS, C, TW = 16000, 343.0, 8e-3
MS = FS / 1e3
SETS = ("rebuild", "v1", "v2", "v3", "v4")


def images(r, tmax):
    """Arrival (samples) and amplitude of the image sources with d/c <= tmax samples, sorted by arrival; the first one is the direct sound."""
    ax = []
    for a, x in enumerate("xyz"):
        L, s, m, b0, b1 = r["L" + x], r["s" + x], r["m" + x], -r[f"beta{2 * a}"], -r[f"beta{2 * a + 1}"]
        k = np.arange(-(n := int(tmax / FS * C / (2 * L)) + 2), n + 1)
        ax.append((np.r_[2 * k * L + s - m, 2 * k * L - s - m] ** 2, np.r_[(b0 * b1) ** np.abs(k), b0 ** np.abs(k - 1) * b1 ** np.abs(k)]))
    d = np.sqrt(ax[0][0][:, None, None] + ax[1][0][None, :, None] + ax[2][0][None, None, :]).ravel()
    g = (ax[0][1][:, None, None] * ax[1][1][None, :, None] * ax[2][1][None, None, :]).ravel()
    t = d / C * FS; q = t <= tmax; t, g, d = t[q], g[q], d[q]; o = np.argsort(t, kind="stable")
    return t[o], (g / (4 * np.pi * d))[o]


def pulses(t, n):
    """One row per image: windowed sinc at 16 kHz."""
    x = np.arange(n)[None, :] - t[:, None]; w = TW * FS
    return np.where(np.abs(x) <= w / 2, np.sinc(x) * .5 * (1 + np.cos(2 * np.pi * x / w)), 0)


def build(r, draws=None):
    y = sf.read(HT / r["rel"] / "RIR/twin.wav")[0]; n = len(y)
    t0 = np.linalg.norm([r["s" + x] - r["m" + x] for x in "xyz"]) / C * FS
    t, a = images(r, t0 + 55 * MS); assert abs(t[0] - t0) < 1e-6
    m = int(t0 + 60 * MS); P = pulses(t, m)
    refl, first5 = (np.arange(len(t)) > 0) & (t <= t0 + 50 * MS), (np.arange(len(t)) > 0) & (t <= t0 + 5 * MS)
    base = a @ P
    e = int(t0 + 48 * MS); g = (base[:e] @ y[:e]) / (base[:e] @ base[:e])
    fade = np.clip((t0 + 50 * MS - np.arange(m)) / (2 * MS), 0, 1)

    def finish(x):
        z = y.copy(); z[:m] = fade * g * x + (1 - fade) * y[:m]
        return z / np.abs(z).max()
    out = {"rebuild": finish(base)}
    info = dict(rel=r["rel"], n_refl=int(refl.sum()), n_refl5=int(first5.sum()), resid=float(np.sum((g * base[:e] - y[:e]) ** 2) / np.sum(y[:e] ** 2)))
    if draws is not None:
        sg, nz, ph = draws
        s = np.ones(len(t)); s[refl] = sg[:refl.sum()]
        out["v1"] = finish((a * s) @ P)
        s4 = np.where(first5, s, 1.); out["v4"] = finish((a * s4) @ P)
        W = 8.0
        i0 = np.ceil(t[refl] - W / 2).astype(int)[:, None] + np.arange(9)
        B = np.zeros((refl.sum(), m)); u = i0 - t[refl][:, None]
        b = np.where(np.abs(u) < W / 2, .5 * (1 + np.cos(2 * np.pi * u / W)), 0) * nz[:refl.sum()]
        np.put_along_axis(B, np.clip(i0, 0, m - 1), b, 1)
        B *= (np.abs(a[refl]) * np.sqrt((P[refl] ** 2).sum(1)) / np.sqrt((B ** 2).sum(1)))[:, None]
        out["v2"] = finish(a[~refl] @ P[~refl] + B.sum(0))
        z = out["rebuild"]; i, j = int(np.ceil(t0 + .5 * MS)), int(np.floor(t0 + 50 * MS)); q = z[i:j]
        F = np.fft.rfft(q); e = np.exp(1j * ph[:len(F)]); e[0] = 1
        if len(q) % 2 == 0:
            e[-1] = 1
        v = np.fft.irfft(F * e, len(q)); k = np.arange(len(q)); c = np.clip(np.minimum(k, len(q) - 1 - k) / (2 * MS), 0, 1)
        h = z.copy(); h[i:j] = np.cos(c * np.pi / 2) * q + np.sin(c * np.pi / 2) * v
        out["v3"] = h / np.abs(h).max()
    return out, info


def work(a):
    r, draws = a
    out, info = build(r, draws)
    meta = json.loads((HT / r["rel"] / "rotated_metadata.json").read_text())
    for v, h in out.items():
        assert np.isfinite(h).all()
        d = DATA / f"w2_{v}" / r["rel"]; (d / "RIR").mkdir(parents=True, exist_ok=True)
        sf.write(str(d / "RIR/twin.wav"), h.astype(np.float32), FS)
        (d / "rotated_metadata.json").write_text(json.dumps({**meta, "twin": {**meta["twin"], "variant": f"w2-{v}", "source": "image-source rebuild, scripts/soundspaces/w2.py"}}, indent=2))
    return info


def draws(recs):
    """Sequential draws in the fixed RIR order (cheap; done in the parent so that the parallel writing cannot change them)."""
    rng = np.random.default_rng(31)
    for r in recs:
        t0 = np.linalg.norm([r["s" + x] - r["m" + x] for x in "xyz"]) / C * FS
        n = len(images(r, t0 + 50 * MS)[0]) - 1
        yield r, (rng.choice([-1., 1.], n), rng.standard_normal((n, 9)), rng.uniform(0, 2 * np.pi, 402))


if __name__ == "__main__":
    recs = pd.read_csv(DATA / "geometry.csv").to_dict("records")
    if sys.argv[1] == "check":
        for r in recs[::60]:
            print(build(r)[1], flush=True)
    else:
        with Pool(16) as p:
            d = pd.DataFrame(p.imap(work, draws(recs), chunksize=4))
        d.to_csv(DATA / "w2_info.csv", index=False)
        print(len(d), "RIRs; reflections <= 50 ms", d.n_refl.describe()[["min", "50%", "max"]].to_dict(), "<= 5 ms", d.n_refl5.describe()[["min", "50%", "max"]].to_dict(),
              "| rebuild residual energy re twin, 0-48 ms: median", d.resid.median(), "max", d.resid.max())
