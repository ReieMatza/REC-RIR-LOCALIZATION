#!/usr/bin/env python3
"""P0 report: reports/positions/P0_data.md (gate D0 at the top) and reports/positions/P0/ (per-pair table, histograms).

Per dataset (rotated tree /storage/reie/data/external-trees/<name>, pairs /storage/reie/data/twin-adapt-pairs/<name>):
  RIRs written, pairs written, pairs kept after the 2 ms rule, ID count (stage-1 rules R1-R13 as a label: id_filter's envelope and quantities,
  R11/R12 on the unclamped room height and RT60 with stage 1's extended ranges, R1 also fails for rooms flagged as not a clean shoebox,
  R13 = the 2 ms rule), distinct kept geometries (room x microphone position x source position, ignoring reverberation settings;
  positions rounded to 1 cm), room-parameter equality on 100 pairs (MyDataset._extract_room_params vs eval_but.compute_room_params_from_row).
Gate D0: P0 is usable for D-big if at least 100 new kept geometries pass the 2 ms rule.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/id_distill"), str(REPO / "scripts/twin_adapt")]
from envelope import EXP, quantities  # noqa: E402

TREES = Path("/storage/reie/data/external-trees")
PAIRS = Path("/storage/reie/data/twin-adapt-pairs")
OUT = REPO / "reports/positions"
EXT_HEIGHT, EXT_RT60 = (2.3, 6.0), (0.12, 1.5)
INFO = {
    "mirage": {"licence": "free of charge for research (MIRaGe page; no explicit licence file)", "source": "https://asap.ite.tul.cz/downloads/mirage/ (Google Drive), MIRaGe_Utils (MIT)",
               "used": "25 OOG positions + grid centre vertex, 6 arrays (central microphone), T60 100/300/600 ms; ATFs estimated from the white-noise recordings"},
    "meshrir": {"licence": "CC BY 4.0", "source": "Zenodo 5500451 (S32-M441_npy.zip)", "used": "S32-M441: 32 sources x 441 microphone points"},
    "ace": {"licence": "CC BY 4.0 (Zenodo record; Imperial's page states CC BY-ND 4.0)", "source": "Zenodo 6257551", "used": "7 rooms x 2 microphone positions x 5 arrays (channel 1)"},
}
SKIPPED = {"meshrir": "MeshRIR S32-M441 (Koyama et al., arXiv:2106.10801; Zenodo 5500451, CC BY 4.0): 441 x 32 IRs downloaded (3.5 GB). Skipped: the positions are given relative to the centre of the "
                      "1 x 1 m measurement square (data.json, pos_mic.npy, pos_src.npy) and the room only as 'approximate dimensions 7.0 x 6.4 x 2.7 m'; where the square, the loudspeakers and the floor "
                      "lie in the room is not given, so the microphone-to-wall distance, the rotation to our frame and the twin cannot be computed.",
           "c4dm": "C4DM classroom (Stewart and Sandler 2010; c4dm.github.io/isophonics.net): 130 omnidirectional RIRs downloaded (51.7 MB). Skipped: positions are given only relative to the "
                   "loudspeaker (50 cm grid, 10 rows x 13 columns, 8th column on axis) and the room only as 'roughly 7.5 x 9 x 3.5 m'; no loudspeaker or microphone coordinates relative to the walls, "
                   "so the microphone-to-wall distance, the rotation to our frame and the twin cannot be computed."}


def rows(name):
    idx = pd.read_csv(PAIRS / name / "index.csv").set_index("rel")
    R = []
    for mp in sorted((TREES / name).rglob("rotated_metadata.json")):
        rel = str(mp.parent.relative_to(TREES / name))
        meta = json.loads(mp.read_text()); r, o, p0 = meta["rotated"], meta["original"], meta.get("p0", {})
        room, mic, src = rel.split("/")
        R.append(dict(dataset=name, rel=rel, room=room, mic=mic, source=src, Lx=r["room_sz_x"], Ly=r["room_sz_y"], Lz_true=p0.get("room_height_true", r["room_sz_z"]),
                      Lz=r["room_sz_z"], mx=r["mic_x"], my=r["mic_y"], mz=r["mic_z"], sx=r["source_x"], sy=r["source_y"], sz=r["source_z"], RT60=r["RT60"],
                      RT60_true=p0.get("RT60_annotated_or_estimated", r["RT60"]), flag=p0.get("room_flag", ""), in_pairs=rel in idx.index,
                      pass_2ms=bool(rel in idx.index and not idx.loc[rel].excluded), residual_ms=float(idx.loc[rel].residual_ms) if rel in idx.index else np.nan,
                      geom=f"{o['room']['width']:.2f}x{o['room']['depth']:.2f}x{o['room']['height']:.2f}|m{o['mic']['width']:.2f},{o['mic']['depth']:.2f},{o['mic']['height']:.2f}|s{o['source']['width']:.2f},{o['source']['depth']:.2f},{o['source']['height']:.2f}"))
    d = pd.DataFrame(R)
    env = json.loads((EXP / "envelope.json").read_text())["envelope"]
    q = quantities(d[["Lx", "Ly", "Lz_true"]], d[["mx", "my", "mz"]], d[["sx", "sy", "sz"]], d.RT60_true)
    for k, v in q.items():
        if k not in ("room_x", "room_y", "room_z", "rt60"):
            d[k] = v
    e = lambda k: (env[k]["min"], env[k]["max"])  # noqa: E731
    inside = lambda x, lim: (x >= lim[0]) & (x <= lim[1])  # noqa: E731
    R_ = {"R1": (d.flag == "") & inside(d.Lx, e("room_x")) & inside(d.Ly, e("room_y")), "R2": d.my < d.mic_wall_other_min, "R3": inside(d.mic_wall_y0, e("mic_wall_y0")),
          "R4": d.mic_side_wall >= e("mic_side_wall")[0], "R5": inside(d.mic_z, e("mic_z")), "R6": d.src_front > 0, "R7": d.src_wall_min >= e("src_wall_min")[0],
          "R8": inside(d.src_z, e("src_z")), "R9": d.elev_abs <= e("elev_abs")[1], "R10": inside(d.dist_h, e("dist_h")), "R11": inside(d.Lz_true, EXT_HEIGHT),
          "R12": inside(d.RT60_true, EXT_RT60), "R13": d.pass_2ms}
    for k, v in R_.items():
        d[k] = v.astype(bool)
    d["ID"] = d[list(R_)].all(1)
    d["fails"] = [" ".join(k for k in R_ if not r[k]) for r in d[list(R_)].to_dict("records")]
    return d


def room_params(name, n=100):
    from test_pair_dataset import test_room_params
    import test_pair_dataset as tp
    tp.PAIRS = PAIRS
    return test_room_params(name, TREES / name, n)


def hist(d, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = d[d.pass_2ms]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    for a, (col, lab) in zip(ax.ravel(), [("angle", "true angle (deg)"), ("dist_h", "source distance, horizontal (m)"), ("mic_wall_y0", "microphone to y = 0 wall (m)"),
                                         ("RT60_true", "RT60, unclamped (s)"), ("Lx", "room x (m)"), ("Ly", "room y (m)")]):
        a.hist(k[col], bins=30, color="#3b6ea5"); a.set_xlabel(lab); a.set_ylabel("kept pairs")
    fig.suptitle(f"{name}: {len(k)} kept pairs (2 ms rule)"); fig.tight_layout()
    (OUT / "P0").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "P0" / f"hist_{name}.png", dpi=80); plt.close(fig)


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    D, rp = [], {}
    for n in names:
        if not (PAIRS / n / "index.csv").exists():
            print("no pairs yet for", n); continue
        d = rows(n); D.append(d); hist(d, n)
        rp[n] = room_params(n)
    d = pd.concat(D, ignore_index=True)
    (OUT / "P0").mkdir(exist_ok=True)
    d.drop(columns=["geom"]).to_csv(OUT / "P0" / "pairs.csv", index=False, float_format="%.4f")
    t = []
    for n, g in d.groupby("dataset", sort=False):
        k = g[g.pass_2ms]
        t.append(dict(dataset=n, rirs=len(g), pairs=int(g.in_pairs.sum()), kept=len(k), id=int(g.ID.sum()), geoms=g.geom.nunique(), kept_geoms=k.geom.nunique(),
                      id_geoms=g[g.ID].geom.nunique(), rooms=g.room.nunique(), rp=f"{rp[n]['n_checked']} checked, max diff {rp[n]['max_abs_diff']:.1e}"))
    T = pd.DataFrame(t)
    tot_g, tot_p = int(T.kept_geoms.sum()), int(T.kept.sum())
    d0 = tot_g >= 100
    fails = d.assign(f=d.fails.str.split()).explode("f").dropna(subset=["f"]).groupby(["dataset", "f"]).size().unstack(fill_value=0)
    o = ["# P0: extra measured data with known geometry\n",
         f"**Total: {tot_g} new kept geometries and {tot_p} kept pairs** (2 ms rule), against dEchorate A0/A1's 14 array × loudspeaker cells. Of them {int(d.ID.sum())} pairs are in distribution "
         f"(stage-1 rules, label only).\n", f"**Gate D0: {'PASS' if d0 else 'FAIL'}** (usable for D-big if ≥ 100 new kept geometries pass the 2 ms rule).\n",
         "Plan: `reports/positions/EXPERIMENTS_POSITIONS.md`, stage P0. Code: `scripts/positions/` (`p0_common.py`, `p0_<dataset>.py`, `p0_report.py`); trees `/storage/reie/data/external-trees/<dataset>` "
         "(rotated frame, B1 clamps), twins `<dataset>-twin/exact` (gen_dechorate_twin_rirs.py), pairs `/storage/reie/data/twin-adapt-pairs/<dataset>` (build_pair_files.py, direct peak = abs-max, 2 ms rule with the "
         "median per recording chain). Per-pair table: `P0/pairs.csv`.\n",
         "| dataset | licence | RIRs | pairs written | kept (2 ms) | ID | distinct geometries | kept geometries | ID geometries | rooms | room-parameter equality |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        o.append(f"| {r.dataset} | {INFO.get(r.dataset, {}).get('licence', '')} | {r.rirs} | {r.pairs} | {r.kept} | {r.id} | {r.geoms} | {r.kept_geoms} | {r.id_geoms} | {r.rooms} | {r.rp} |")
    o += ["", "Geometry = room × microphone position × source position, ignoring reverberation settings (MIRaGe's three T60 settings share one geometry). ID = all of R1–R13 (R11/R12 on the unclamped "
          "height and RT60 with stage 1's extended ranges; R1 fails for rooms flagged as not a clean shoebox).\n", "## Failing rules (pairs; a pair can fail several)\n",
          "| dataset | " + " | ".join(fails.columns) + " |", "|---|" + "---|" * len(fails.columns)]
    for n, r in fails.iterrows():
        o.append(f"| {n} | " + " | ".join(str(v) for v in r.values) + " |")
    o += ["", "## Per dataset\n"]
    for n in T.dataset:
        info = INFO.get(n, {})
        geo = json.loads((TREES / n / "geometry.json").read_text()) if (TREES / n / "geometry.json").exists() else None
        o += [f"### {n}\n", f"- Source: {info.get('source', '')}. Used: {info.get('used', '')}.", f"- Licence: {info.get('licence', '')}.",
              f"- Geometry source and choices: see the docstring of `scripts/positions/p0_{n}.py`." + (f" Peak vs time of flight (samples): {geo.get('peak_minus_tof_samples')}." if geo and "peak_minus_tof_samples" in geo else ""),
              f"- Histograms: `P0/hist_{n}.png`.", ""]
    o += ["## Skipped\n"] + [f"- {v}" for v in SKIPPED.values()] + [""]
    (OUT / "P0_data.md").write_text("\n".join(o))
    print("\n".join(o[:4])); print(T.to_string())
    return T, d0


if __name__ == "__main__":
    main(sys.argv[1:] or ["mirage", "meshrir", "ace"])
