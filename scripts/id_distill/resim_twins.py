#!/usr/bin/env python3
"""ID-distill stage 1b.2: dEchorate ID twins re-simulated with the room height and/or RT60 inside the corpus range.

  build   replay of gen_dechorate_twin_rirs.py (rng 2024, sorted samples) gives each stored twin's accepted absorption-weight
          draw. With the same draw and positions: H = height 2.5 m, T = max(RT60, 0.2 s), HT = both; the reflection
          coefficients are solved again for the new room / RT60 (Sabine, as in the generator). No redraw, so the weights stay
          the stored twin's; the fit error is reported. Same output format (peak-normalised 16-bit wav).
          Control: the unchanged variant is simulated too and compared with the stored wav (not written).
  run     locked model, dEchorate protocol, on H, T, HT. The original twins were evaluated in stage 1 with the same protocol,
          the same 685 RIRs in the same order (hence the same speech and noise): those predictions are reused.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
from twin_check import DATA, FS, geom, sim  # noqa: E402

OUT = Path("/storage/reie/experiments/id-distill/stage1b")
VAR = {"H": (2.5, None), "T": (None, .2), "HT": (2.5, .2)}


def draw(L, rt, rng):
    """solve_beta of the twin generator, returning the accepted weights too."""
    from dataset.gen_rir import beta_SabineEstimation
    from scripts.gen_dechorate_twin_rirs import ABS_WEIGHT_LIMS, MAX_ABS_TRIES, T60_ERROR_TOL
    best = None
    for _ in range(MAX_ABS_TRIES):
        w = [float(rng.uniform(lo, hi)) for lo, hi in ABS_WEIGHT_LIMS]
        beta, e = beta_SabineEstimation(L, rt, abs_weights=list(w))
        e = float(np.ravel(e)[0])
        if best is None or e < best[2]:
            best = (w, beta, e)
        if e <= T60_ERROR_TOL:
            return w, beta, e
    return best


def build():
    from dataset.gen_rir import beta_SabineEstimation
    c = pd.read_csv("/storage/reie/experiments/id-distill/candidates.csv", keep_default_na=False)
    ids = set(c[(c.dataset == "dEchorate") & (c.ID.astype(int) == 1)].rel)
    root, rng, rows, ctl = DATA / "dechorate-arr01", np.random.default_rng(2024), [], []
    for mp in sorted(root.rglob("rotated_metadata.json")):
        rel = str(mp.parent.relative_to(root))
        twin = DATA / "dechorate-arr01-twin/exact" / rel
        meta = json.loads((twin / "rotated_metadata.json").read_text())
        L, m, s, rt, _, _ = geom(meta["rotated"])
        w, beta, e = draw(L, rt, rng)
        assert e == meta["twin"]["t60_fit_error"], rel
        if rel not in ids:
            continue
        h = sim(L, s, m, rt, beta); h = h / np.abs(h).max()
        ctl.append(np.abs(h - sf.read(twin / "RIR/twin.wav")[0]).max())
        for v, (hgt, tmin) in VAR.items():
            L2, rt2 = L.copy(), rt if tmin is None else max(rt, tmin)
            if hgt:
                L2[2] = hgt
            b2, e2 = beta_SabineEstimation(L2, rt2, abs_weights=list(w))
            e2 = float(np.ravel(e2)[0])
            x = sim(L2, s, m, rt2, b2); x = x / np.abs(x).max()
            assert np.isfinite(x).all()
            d = OUT / "twins" / v / rel
            (d / "RIR").mkdir(parents=True, exist_ok=True)
            sf.write(str(d / "RIR/twin.wav"), x.astype(np.float32), FS)
            mt = json.loads(json.dumps(meta))
            mt["rotated"].update(room_sz_z=float(L2[2]), RT60=rt2, volume=float(L2.prod()))
            mt["twin"].update(variant=f"stage1b-{v}", t60_fit_error=e2, gpuRIR_T60=rt2, abs_weights=w)
            (d / "rotated_metadata.json").write_text(json.dumps(mt, indent=2))
            rows.append(dict(variant=v, rel=rel, height=L2[2], RT60=rt2, RT60_stored=rt, fit_err=e2, fit_err_stored=e))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "resim_index.csv", index=False)
    print("control, max |replay - stored wav|:", max(ctl), "n", len(ctl))
    print(r.groupby("variant").agg(n=("rel", "size"), rt_min=("RT60", "min"), h=("height", "max"), err_max=("fit_err", "max"),
                                   n_err_gt_5ms=("fit_err", lambda x: int((x > .005).sum())), err_stored_max=("fit_err_stored", "max")))


def run():
    from big_eval import dech
    from zeroshot import LOCKED
    for v in VAR:
        dech(LOCKED, OUT / "twins" / v, OUT / f"eval_{v}", "normal", "cuda:0")
    print("ALL DONE")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]]()
