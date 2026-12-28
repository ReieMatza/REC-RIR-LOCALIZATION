#!/usr/bin/env python3
"""SS1/SS2 inputs from the HT twins of stage 1b.2 (project venv; reads only).

  geometry   <DATA>/geometry.csv: the 685 dEchorate ID A0/A1 RIRs in evaluation order: room at HT height, source, microphone, HT RT60, the six
             energy absorption coefficients 1 - beta^2 of the HT twin (weights stored in its metadata, solved again as in resim_twins.py), the twin's
             length, and a flag for the 50 control RIRs (round robin over array x source x configuration, rng 2024).
             The twin generator drew the absorption weights per RIR, not per configuration, so the coefficients are per RIR.
             Check: gpuRIR with these coefficients reproduces the stored HT wavs of the 50 control RIRs.
  surfaces   <DATA>/control/gpurir_surfaces.npz: for the 50 control RIRs, gpuRIR with one reflecting surface at a time (reference arrivals).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", REPO / "scripts/id_distill"):
    sys.path.insert(0, str(p))
DATA = Path("/storage/reie/data/soundspaces")
HT = Path("/storage/reie/experiments/id-distill/stage1b/twins/HT")


def main():
    from dataset.gen_rir import beta_SabineEstimation
    from twin_check import FS, geom, sim
    rows = []
    for mp in sorted(HT.rglob("rotated_metadata.json")):
        rel, meta = str(mp.parent.relative_to(HT)), json.loads(mp.read_text())
        L, m, s, rt, m0, s0 = geom(meta["rotated"])
        assert L[2] == 2.5 and rt >= .2 and (m == m0).all() and (s == s0).all(), rel
        beta, e = beta_SabineEstimation(L, rt, abs_weights=list(meta["twin"]["abs_weights"]))
        assert abs(float(np.ravel(e)[0]) - meta["twin"]["t60_fit_error"]) < 1e-9, rel
        room, mic, src = rel.split("/")
        rows.append(dict(rel=rel, room=room, array=mic[:2], mic=mic, source=src, RT60=rt, n_twin=sf.info(mp.parent / "RIR/twin.wav").frames,
                         **dict(zip(("Lx", "Ly", "Lz"), L)), **dict(zip(("sx", "sy", "sz"), s)), **dict(zip(("mx", "my", "mz"), m)),
                         **{f"beta{i}": float(b) for i, b in enumerate(beta)}, **{f"alpha{i}": float(1 - np.float64(b) ** 2) for i, b in enumerate(beta)}))
    d = pd.DataFrame(rows); assert len(d) == 685
    # 50 control RIRs: cycle over the 14 array x source cells, each time a random RIR of the least used configuration
    rng, used, pick = np.random.default_rng(2024), {r: 0 for r in d.room.unique()}, []
    cells = [g.index.to_numpy() for _, g in d.groupby(["array", "source"])]
    while len(pick) < 50:
        for c in cells:
            q = [i for i in rng.permutation(c) if i not in pick]
            i = min(q, key=lambda i: used[d.room[i]]); pick.append(i); used[d.room[i]] += 1
            if len(pick) == 50:
                break
    d["control"] = d.index.isin(pick)
    DATA.mkdir(parents=True, exist_ok=True); (DATA / "control").mkdir(exist_ok=True)
    d.to_csv(DATA / "geometry.csv", index=False)
    c = d[d.control]
    print("control RIRs per cell", c.groupby(["array", "source"]).size().to_dict(), "per room", c.room.value_counts().to_dict())
    dif, out = [], {}
    for r in c.itertuples():
        L, s, m = np.array([r.Lx, r.Ly, r.Lz]), np.array([r.sx, r.sy, r.sz]), np.array([r.mx, r.my, r.mz])
        beta = np.array([getattr(r, f"beta{i}") for i in range(6)], dtype=np.float32)
        h = sim(L, s, m, r.RT60, beta)
        dif.append(np.abs(h / np.abs(h).max() - sf.read(HT / r.rel / "RIR/twin.wav")[0]).max())
        for k in range(6):
            b = np.zeros(6, np.float32); b[k] = beta[k]
            out[f"{r.rel}|{k}"] = sim(L, s, m, r.RT60, b)
        out[f"{r.rel}|direct"] = sim(L, s, m, r.RT60, np.zeros(6, np.float32))
    np.savez(DATA / "control/gpurir_surfaces.npz", **out)
    print("gpuRIR with these coefficients vs stored HT wavs, max |diff|:", max(dif), "n", len(dif))


if __name__ == "__main__":
    main()
