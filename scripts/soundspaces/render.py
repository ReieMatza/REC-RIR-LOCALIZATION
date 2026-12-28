#!/usr/bin/env python3
"""SS1/SS2 rendering with RLR-Audio-Propagation (run with /storage/reie/.venv_soundspaces/bin/python).

  scenes     the 685 geometry.csv RIRs at scattering 0 (diffraction off), 0.1, 0.3, 0.6 (diffraction on):
             <DATA>/<set>/<rel>/{rotated_metadata.json, RIR/twin.wav}, set = s00 s01 s03 s06, and the same RIRs without the 1/sqrt(pi)
             factor in <set>_nocal (descriptive extra)
  surfaces   <DATA>/control/rlr_surfaces.npz: the 50 control RIRs with one reflecting surface at a time
  speed      RIRs per second at three ray settings, 1 and all threads

Fixed before any model result, from tests with a single reflecting wall (SS1.md):
  - absorption in the engine is an energy fraction (rendered energy proportional to 1 - a), so the twin's 1 - beta^2 is used as it is;
  - listener radius 0.01 m: with the default 0.1 m every arrival is 0.1 m / c = 0.29 ms early;
  - the first reflection, specular or diffuse, carries pi times the physical energy relative to the engine's direct sound: the indirect part is rendered
    separately and scaled by 1/sqrt(pi). This is right for the early reflections only: the engine's energy per order falls below the image-source value with
    the order (about 1/3 of it, after the scaling, from 50 ms on), at every ray count and radius;
  - reflections travel at 339.5 m/s (slope of the arrival lag over 4.7-46 m path length, one reflecting wall) and the direct sound at 344 m/s, the twins at
    343 m/s: the geometry of the indirect part is scaled by 339.5 / 343, its amplitude by the same factor to undo the change of 1/r.
48 kHz, 4 bands (engine default), resampled to 16 kHz, cut to the HT twin's length, peak-normalised, 16-bit wav (as the twins).
"""
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rlr  # noqa: E402

DATA = Path("/storage/reie/data/soundspaces")
HT = Path("/storage/reie/experiments/id-distill/stage1b/twins/HT")
FS, UP, CAL, SPEED = 16000, 3, 1 / np.sqrt(np.pi), 339.5 / 343.0
RAYS = dict(indirectRayCount=50000, sourceRayCount=3000)
SETS = {"s00": (0., 0), "s01": (.1, 1), "s03": (.3, 1), "s06": (.6, 1)}
THREADS, PROCS = 4, 12


def records():
    text = ("rel", "room", "array", "mic", "source", "control")
    return [{k: v if k in text else float(v) for k, v in r.items()} for r in csv.DictReader(open(DATA / "geometry.csv"))]


def parts(r, scat, diffraction, alpha=None, threads=THREADS, rays=RAYS):
    """Direct and indirect part (engine scale) at 16 kHz, length n_twin."""
    L, s, m = (r["Lx"], r["Ly"], r["Lz"]), (r["sx"], r["sy"], r["sz"]), (r["mx"], r["my"], r["mz"])
    al = [r[f"alpha{i}"] for i in range(6)] if alpha is None else alpha
    n = int(r["n_twin"])
    kw = dict(listener_radius=.01, sampleRate=float(FS * UP), maxIRLength=n / FS + .05, threadCount=threads, diffraction=diffraction, **rays)
    out = []
    for k in ("indirect", "direct"):
        q = SPEED if k == "direct" else 1.0  # k is the part switched off: "direct" off = indirect render
        h = q * rlr.render(*[[x * q for x in v] for v in (L, s, m)], al, scat, **{**kw, k: 0})
        h = np.pad(h, (0, max(0, UP * n - len(h))))[:UP * n]
        out.append(resample_poly(h, 1, UP) * UP)
    return out


def scene(a):
    r, name = a
    scat, dif = SETS[name]
    D, I = parts(r, scat, dif)
    meta = json.loads((HT / r["rel"] / "rotated_metadata.json").read_text())
    ref = meta.pop("twin")
    for tag, g in (("", CAL), ("_nocal", 1.)):
        h = D + g * I
        assert np.isfinite(h).all() and np.abs(D).max() > 0
        d = DATA / (name + tag) / r["rel"]
        (d / "RIR").mkdir(parents=True, exist_ok=True)
        sf.write(str(d / "RIR/twin.wav"), (h / np.abs(h).max()).astype(np.float32), FS)
        meta["twin"] = dict(variant=f"soundspaces-{name}{tag}", source="RLR-Audio-Propagation 4fd446b", scattering=scat, diffraction=bool(dif), indirect_scale=float(g), indirect_geometry_scale=SPEED,
                            absorption=[r[f"alpha{i}"] for i in range(6)], measured_from=ref["measured_from"], **RAYS)
        (d / "rotated_metadata.json").write_text(json.dumps(meta, indent=2))


def surface(r):
    out = {}
    for k in range(6):
        al = [1.] * 6; al[k] = r[f"alpha{k}"]
        D, I = parts(r, 0., 0, alpha=al)
        out[f"{r['rel']}|{k}"] = I
    out[f"{r['rel']}|direct"] = D
    return out


def speed(g):
    import os
    rt = sorted(r["RT60"] for r in g)[len(g) // 2]
    r = next(r for r in g if r["RT60"] == rt)
    print(f"scene {r['rel']}, RT60 {r['RT60']} s, length {r['n_twin'] / FS:.2f} s, scattering 0.3, diffraction on; load average {os.getloadavg()[0]:.0f} of {os.cpu_count()} threads")
    for lab, rays in (("high speed (500 / 200 rays, SoundSpaces code)", dict(indirectRayCount=500, sourceRayCount=200)), ("engine default (5000 / 200)", dict(indirectRayCount=5000, sourceRayCount=200)), ("used here (50000 / 3000)", RAYS)):
        for t in (1, os.cpu_count()):
            t0, n = time.time(), 0
            while time.time() - t0 < 4 or n < 2:
                parts(r, .3, 1, threads=t, rays=rays); n += 1
            print(f"{lab}; {t} threads; {n / (time.time() - t0):.2f} RIR/s ({n} timed, each = direct + indirect render)", flush=True)


if __name__ == "__main__":
    recs = records()
    t0 = time.time()
    for c in sys.argv[1:]:
        if c == "speed":
            speed(recs)
        elif c == "surfaces":
            with Pool(PROCS) as p:
                o = p.map(surface, [r for r in recs if r["control"] == "True"], chunksize=1)
            np.savez(DATA / "control/rlr_surfaces.npz", **{k: v for d in o for k, v in d.items()}); print("surfaces", len(o), f"{time.time() - t0:.0f} s")
        else:
            with Pool(PROCS) as p:
                for i, _ in enumerate(p.imap_unordered(scene, [(r, c) for r in recs], chunksize=4)):
                    if i % 100 == 99:
                        print(c, i + 1, f"{time.time() - t0:.0f} s", flush=True)
            print(c, "done", len(recs), f"{time.time() - t0:.0f} s")
