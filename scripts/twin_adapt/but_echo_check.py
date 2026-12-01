#!/usr/bin/env python3
"""Twin-adapt phase 1.2: S1-style echo-timing check per BUT room (no model, no GPU).

For every RIR in the but-all tree (16 kHz, the rate BUT distributes): predicted arrival times of the direct
sound and the six first-order reflections from the stated geometry (image sources in the original frame;
timing is rotation invariant). BUT RIRs are delay-compensated, so the direct peak is located in the signal
(abs-max in 1-5 ms) and reflections are placed at their predicted delay relative to it. A hit is a prominent
peak within +-0.25 ms (S1: prominence >= 5% of |direct| and >= 5x the pre-onset noise).

Hypotheses: original; mirror_x (x -> Lx - x for mic and source); mirror_y; plus diagnostics:
swap_xy (room width/depth extents swapped, positions kept) and chance controls (all predicted
reflection delays shifted by +-0.75 ms; hit rate there estimates the chance of a hit from peak density).

Room passes if: original first-order hit rate >= 0.7, median |timing error| of hits <= 0.15 ms, and the
original hit rate >= every alternative's (mirror_x, mirror_y).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import find_peaks

ROOT = Path("/storage/reie/data/but-all")
OUT = Path("/storage/reie/experiments/twin-adapt/phase1/but_echo")
FS = 16000
TOL_S = 0.00025
PROM_FRAC = 0.05
SURF = ("x0", "xL", "y0", "yL", "z0", "zL")
HYPOS = ("original", "mirror_x", "mirror_y", "swap_xy", "chance_plus", "chance_minus")


def images(s, L):
    sx, sy, sz = s
    Lx, Ly, Lz = L
    return {
        "x0": (-sx, sy, sz), "xL": (2 * Lx - sx, sy, sz),
        "y0": (sx, -sy, sz), "yL": (sx, 2 * Ly - sy, sz),
        "z0": (sx, sy, -sz), "zL": (sx, sy, 2 * Lz - sz),
    }


def geometry(meta, hypo):
    o = meta["original"]
    L = [o["room"]["width"], o["room"]["depth"], o["room"]["height"]]
    m = [o["mic"]["width"], o["mic"]["depth"], o["mic"]["height"]]
    s = [o["source"]["width"], o["source"]["depth"], o["source"]["height"]]
    if hypo == "mirror_x":
        m[0], s[0] = L[0] - m[0], L[0] - s[0]
    elif hypo == "mirror_y":
        m[1], s[1] = L[1] - m[1], L[1] - s[1]
    elif hypo == "swap_xy":
        L[0], L[1] = L[1], L[0]
    return m, s, L


def score(x, meta, hypo, c):
    m, s, L = geometry(meta, hypo)
    lo, hi = int(0.001 * FS), int(0.005 * FS)
    d_idx = lo + int(np.argmax(np.abs(x[lo:hi])))
    d_amp = float(x[d_idx])
    noise = float(np.median(np.abs(x[: max(8, lo)])))
    prom = max(PROM_FRAC * abs(d_amp), 5.0 * noise, 1e-8)
    peaks, _ = find_peaks(np.abs(x), prominence=prom, distance=5)
    t_dir = math.dist(m, s) / c
    shift = {"chance_plus": 0.00075, "chance_minus": -0.00075}.get(hypo, 0.0)
    rows = []
    for surf, img in images(s, L).items():
        t_al = d_idx / FS + (math.dist(m, img) / c - t_dir) + shift
        if peaks.size:
            errs = peaks / FS - t_al
            j = int(np.argmin(np.abs(errs)))
            hit = abs(errs[j]) <= TOL_S
            err = 1000.0 * float(errs[j]) if hit else float("nan")
        else:
            hit, err = False, float("nan")
        rows.append({"surface": surf, "hit": bool(hit), "timing_err_ms": err,
                     "delay_ms": 1000.0 * (t_al - d_idx / FS - shift)})
    glob_idx = int(np.argmax(np.abs(x)))
    return rows, d_idx, glob_idx


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for mp in sorted(ROOT.rglob("rotated_metadata.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        wav = sorted((mp.parent / "RIR").glob("*.wav"))[-1]
        x, fs = sf.read(str(wav))
        assert fs == FS
        temp = meta["twin_adapt"].get("env_temp_c")
        temp = 20.0 if temp is None or temp != temp else float(temp)
        c = 331.3 + 0.606 * temp
        rel = str(mp.parent.relative_to(ROOT))
        room = rel.split("/")[0]
        for h in HYPOS:
            rows, d_idx, g_idx = score(np.asarray(x, dtype=np.float64), meta, h, c)
            for r in rows:
                r.update(rir=rel, room=room, hypothesis=h, direct_idx=d_idx,
                         direct_is_global_max=(g_idx == d_idx))
                recs.append(r)
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "but_echo_per_reflection.csv.gz", index=False)

    out = []
    for (room, h), g in df.groupby(["room", "hypothesis"]):
        te = g.loc[g["hit"], "timing_err_ms"].abs()
        out.append({"room": room, "hypothesis": h, "n_rirs": g["rir"].nunique(),
                    "hit_rate": g["hit"].mean(), "median_abs_err_ms": te.median() if len(te) else float("nan")})
    summ = pd.DataFrame(out)
    piv = summ.pivot(index="room", columns="hypothesis", values="hit_rate")
    err = summ[summ.hypothesis == "original"].set_index("room")["median_abs_err_ms"]
    n = summ[summ.hypothesis == "original"].set_index("room")["n_rirs"]
    dom = df[df.hypothesis == "original"].groupby("room").apply(
        lambda g: g.drop_duplicates("rir")["direct_is_global_max"].mean())
    table = pd.DataFrame({
        "n_pairs": n, "hit_rate_original": piv["original"], "median_abs_err_ms": err,
        "hit_rate_mirror_x": piv["mirror_x"], "hit_rate_mirror_y": piv["mirror_y"],
        "hit_rate_swap_xy": piv["swap_xy"],
        "hit_rate_chance": (piv["chance_plus"] + piv["chance_minus"]) / 2,
        "frac_direct_is_global_max": dom,
    })
    table["pass"] = (
        (table.hit_rate_original >= 0.7)
        & (table.median_abs_err_ms <= 0.15)
        & (table.hit_rate_original >= table[["hit_rate_mirror_x", "hit_rate_mirror_y"]].max(axis=1) - 1e-12)
    )
    table.to_csv(OUT / "but_echo_rooms.csv")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    passing = table[table["pass"]]
    g1 = {"n_passing_rooms": int(len(passing)), "n_pairs_passing": int(passing.n_pairs.sum()),
          "passing_rooms": list(passing.index), "G1_pass": bool(len(passing) >= 3 and passing.n_pairs.sum() >= 1000)}
    (OUT / "g1.json").write_text(json.dumps(g1, indent=2))
    print(json.dumps(g1, indent=2))


if __name__ == "__main__":
    main()
