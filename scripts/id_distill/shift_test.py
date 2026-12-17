#!/usr/bin/env python3
"""ID-distill stage 1c (evaluation only, locked model).

  build   1c.1: position-shift RIRs. Cells A0xS8, A1xS8, A0xS1 (failing), A0xS2, A1xS3 (controls); the array's middle microphone
          (M02, M07); source or microphone moved by 0.1 / 0.25 / 0.5 m along +-x, +-y of the rotated frame (x parallel to the
          microphone's wall, y away from it). 9 rooms: dEchorate plan, height 2.5 m, RT60 0.2 / 0.4 / 0.6 s x absorption draws of
          seeds 1-3 (solve_beta of the twin generator; one draw per RT60 and seed, shared by all positions). Positions failing
          R2-R10 are dropped and listed.
          1c.2: tree of the 685 measured ID RIRs (RIR symlinked) with clamped metadata (height >= 2.5 m, RT60 >= 0.2 s).
  run     both evaluations (1c.1: 10 clips per RIR; 1c.2: 20; SNR 20 dB, seed 42)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
from envelope import EXP, quantities  # noqa: E402
from twin_check import DATA, FS, sim  # noqa: E402

OUT = EXP / "stage1c"
CELLS = {"A0xS8": ("A0_M02", "S8", "failing"), "A1xS8": ("A1_M07", "S8", "failing"), "A0xS1": ("A0_M02", "S1", "failing"),
         "A0xS2": ("A0_M02", "S2", "control"), "A1xS3": ("A1_M07", "S3", "control")}
H_MIN, T_MIN = 2.5, 0.2


def clamp(rot):
    """Amendment B1: metadata into the corpus range."""
    r = dict(rot)
    r["room_sz_z"], r["RT60"] = max(float(r["room_sz_z"]), H_MIN), max(float(r["RT60"]), T_MIN)
    r["volume"] = r["room_sz_x"] * r["room_sz_y"] * r["room_sz_z"]
    return r


def rules(L, m, s, env):
    q = {k: float(v[0]) for k, v in quantities(L[None], m[None], s[None], [.2]).items()}
    i = lambda k: env[k]["min"] <= q[k] <= env[k]["max"]  # noqa: E731
    ok = {"R2": q["mic_wall_y0"] < q["mic_wall_other_min"], "R3": i("mic_wall_y0"), "R4": q["mic_side_wall"] >= env["mic_side_wall"]["min"],
          "R5": i("mic_z"), "R6": q["src_front"] > 0, "R7": q["src_wall_min"] >= env["src_wall_min"]["min"], "R8": i("src_z"),
          "R9": q["elev_abs"] <= env["elev_abs"]["max"], "R10": i("dist_h")}
    return [k for k, v in ok.items() if not v], q


def build():
    from scripts.gen_dechorate_twin_rirs import solve_beta
    env = json.loads((EXP / "envelope.json").read_text())["envelope"]
    rows = []
    for cell, (mic, src, kind) in CELLS.items():
        r = json.loads((DATA / f"dechorate-arr01/dEchorate_000000/{mic}/{src}/rotated_metadata.json").read_text())["rotated"] \
            if (DATA / f"dechorate-arr01/dEchorate_000000/{mic}/{src}").exists() else None
        assert r, (cell, "no stored position")
        L = np.array([r["room_sz_x"], r["room_sz_y"], H_MIN])
        m0, s0 = np.array([r["mic_x"], r["mic_y"], r["mic_z"]]), np.array([r["source_x"], r["source_y"], r["source_z"]])
        pos = [("none", "", 0., m0, s0)]
        for who in ("source", "mic"):
            for d in (.1, .25, .5):
                for ax, v in (("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0))):
                    dv = d * np.array(v, float)
                    pos.append((who, ax, d, m0 + dv * (who == "mic"), s0 + dv * (who == "source")))
        betas = {(t, k): solve_beta(L, t, np.random.default_rng(k)) for t in (.2, .4, .6) for k in (1, 2, 3)}
        for who, ax, d, m, s in pos:
            bad, q = rules(L, m, s, env)
            name = "p00_none" if who == "none" else f"{who}_{ax}_{d:.2f}".replace("+", "p").replace("-", "n")
            row = dict(cell=cell, kind=kind, pos=name, moved=who, axis=ax, d=d, angle=q["angle"], dist=q["dist_h"], elev=q["elev"], fails=" ".join(bad), kept=int(not bad))
            rows.append(row)
            if bad:
                continue
            for (t, k), (beta, err) in betas.items():
                x = sim(L, s, m, t, beta)
                x = x / np.abs(x).max()
                o = OUT / "shift_tree" / cell / name / f"rt{t}_w{k}"
                (o / "RIR").mkdir(parents=True, exist_ok=True)
                sf.write(str(o / "RIR/twin.wav"), x.astype(np.float32), FS)
                (o / "rotated_metadata.json").write_text(json.dumps({
                    "environment": {"env_name": cell}, "scenario": {"microphone": f"{name}_rt{t}_w{k}", "speaker": src}, "rotation": {"mode": "stage1c"},
                    "rotated": dict(RT60=t, room_sz_x=L[0], room_sz_y=L[1], room_sz_z=L[2], volume=float(L.prod()), mic_x=m[0], mic_y=m[1], mic_z=m[2],
                                    source_x=s[0], source_y=s[1], source_z=s[2]), "fit_err": float(np.ravel(err)[0])}))
    p = pd.DataFrame(rows); p.to_csv(OUT / "positions.csv", index=False)
    print(p.groupby("cell").kept.agg(["size", "sum"])); print(p[p.kept == 0][["cell", "pos", "fails"]].to_string())
    print(p[p.moved == "none"]); print("max fit err", max(float(np.ravel(e)[0]) for _, e in betas.values()))
    c = pd.read_csv(EXP / "candidates.csv", keep_default_na=False)
    ids = c[(c.dataset == "dEchorate") & (c.ID.astype(int) == 1)].rel
    for rel in ids:
        o = OUT / "meas_clamped" / rel
        o.mkdir(parents=True, exist_ok=True)
        meta = json.loads((DATA / "dechorate-arr01" / rel / "rotated_metadata.json").read_text())
        meta["rotated_unclamped"], meta["rotated"] = meta["rotated"], clamp(meta["rotated"])
        (o / "rotated_metadata.json").write_text(json.dumps(meta, indent=1))
        if not (o / "RIR").exists():
            os.symlink((DATA / "dechorate-arr01" / rel / "RIR").resolve(), o / "RIR")
    print("measured clamped", len(ids))


def run():
    from big_eval import dech
    from zeroshot import LOCKED
    dech(LOCKED, OUT / "shift_tree", OUT / "eval_shift", "normal", "cuda:0", clips=10)
    dech(LOCKED, OUT / "meas_clamped", OUT / "eval_meas_clamped", "normal", "cuda:0")
    print("ALL DONE")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"build": build, "run": run}[sys.argv[1]]()
