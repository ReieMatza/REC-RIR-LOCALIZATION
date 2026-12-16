#!/usr/bin/env python3
"""ID-distill stage 1.2: rules R1-R13 for every candidate RIR (reports/id-distill/EXPERIMENTS_ID_DISTILL.md).

Candidates: dEchorate, all 6 arrays x 5 mics x 7 sources (S0-S3 directional, S6-S8 omnidirectional) x 11 configurations
(2310; the 22 A0/A1 RIRs that prepare_dechorate_arr01 dropped as "behind" are rebuilt here from the CSV: geometry only, no
pair file, so R13 is not evaluated for them) and BUT, every measurement of the 9 rooms (1674).
Readings (stated in stage1.md):
  R1 plan sizes in the rotated frame, L-shape flag from BUT's metadata; R10 is checked on the horizontal distance
  (the generator's radius; the model's distance label); R12 uses rotated.RT60 (BUT: room median of the annotations);
  R13 = pair passes the 2 ms rule (index.csv `excluded`), and for BUT also the room-level geometry-consistency share >= 0.8.
Out: <EXP>/candidates.csv (one row per RIR) and reports/id-distill/stage1/candidates.csv when under 1 MB.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from envelope import EXP, quantities  # noqa: E402
from scripts.prepare_dechorate_arr01 import CSV_PATH, RT60_1KHZ, nearest_wall, rotate_to_y0  # noqa: E402

DATA = Path("/storage/reie/data")
PAIRS = DATA / "twin-adapt-pairs"
REP = REPO / "reports/id-distill/stage1"
EXT_HEIGHT, EXT_RT60 = (2.3, 6.0), (0.12, 1.5)
C_SOUND = 343.0
RULES = [f"R{i}" for i in range(1, 14)]


def tree_rows(tree, dataset):
    idx = pd.read_csv(PAIRS / tree / "index.csv").set_index("rel")
    root, rows = DATA / tree, []
    for mp in sorted(root.rglob("rotated_metadata.json")):
        rel = str(mp.parent.relative_to(root))
        meta = json.loads(mp.read_text())
        r, o, p = meta["rotated"], meta["original"], idx.loc[rel]
        ta = meta.get("twin_adapt") or {}
        room, mic, src = rel.split("/")
        rows.append(dict(dataset=dataset, tree=tree, rel=rel, room=room, array=mic.split("_")[0] if dataset == "dEchorate" else "",
                         mic=mic, source=src, src_type=p.src_type, l_shaped=bool(ta.get("l_shaped_room", False)),
                         Lx=r["room_sz_x"], Ly=r["room_sz_y"], Lz=r["room_sz_z"], mx=r["mic_x"], my=r["mic_y"], mz=r["mic_z"],
                         sx=r["source_x"], sy=r["source_y"], sz=r["source_z"], RT60=r["RT60"],
                         rt60_pair=r.get("RT60_pair_annotated", np.nan),
                         omx=o["mic"]["width"], omy=o["mic"]["depth"], osx=o["source"]["width"], osy=o["source"]["depth"],
                         pair_residual_ms=p.residual_ms, pass_2ms=not bool(p.excluded),
                         d_meas=meta["acoustics_from_mic_meta"]["rir_distance_m"] if dataset == "BUT" else np.nan))
    assert len(rows) == len(idx), (tree, len(rows), len(idx))
    return rows


def missing_dechorate(have):
    """A0/A1 candidates not in the tree (dropped there by the 'back' filter)."""
    ref = json.loads((DATA / "dechorate-arr01/dEchorate_000000/A0_M00/S0/rotated_metadata.json").read_text())["original"]["room"]
    Lx, Ly, Lz = ref["width"], ref["depth"], ref["height"]
    rows, seen = [], set()
    for r in csv.DictReader(CSV_PATH.open(encoding="utf-8")):
        if r["mic_type"] != "capsule" or r["src_signal"] != "chirp" or r["src_type"] not in ("directional", "omnidirectional"):
            continue
        a, m, s = int(float(r["array_id"])), int(float(r["mic_id"])), int(float(r["src_id"]))
        rel = f"dEchorate_{r['room_code']}/A{a}_M{m:02d}/S{s}"
        if rel in have or rel in seen:
            continue
        seen.add(rel)
        g = [float(r[k]) for k in ("mic_pos_x", "mic_pos_y", "mic_pos_z", "src_pos_x", "src_pos_y", "src_pos_z")]
        mx, my, mz, sx, sy, sz, X, Y, *_ = rotate_to_y0(*g, nearest_wall(g[0], g[1], Lx, Ly)[0], Lx, Ly)
        rows.append(dict(dataset="dEchorate", tree="", rel=rel, room=rel.split("/")[0], array=f"A{a}", mic=f"A{a}_M{m:02d}",
                         source=f"S{s}", src_type=r["src_type"], l_shaped=False, Lx=X, Ly=Y, Lz=Lz, mx=mx, my=my, mz=mz,
                         sx=sx, sy=sy, sz=sz, RT60=RT60_1KHZ[r["room_code"]], omx=g[0], omy=g[1], osx=g[3], osy=g[4]))
    return rows


def main():
    env = json.loads((EXP / "envelope.json").read_text())["envelope"]
    rows = tree_rows("dechorate-arr01", "dEchorate") + tree_rows("dechorate-arrX", "dEchorate")
    extra = missing_dechorate({r["rel"] for r in rows})
    rows += extra + tree_rows("but-all", "BUT")
    d = pd.DataFrame(rows)
    nd, nb = (d.dataset == "dEchorate").sum(), (d.dataset == "BUT").sum()
    assert nd == 2310 and nb == 1674 and not d.duplicated(["dataset", "rel"]).any(), (nd, nb)

    # does any tree need a re-rotation? (recomputed nearest plan wall, rotated frame)
    w = np.stack([d.my, d.mx, d.Lx - d.mx, d.Ly - d.my], 1)
    d["nearest_wall"] = np.array(["y0", "x0", "xL", "yL"])[w.argmin(1)]
    print("RIRs whose nearest wall is not y=0 in the tree frame:", int((d.nearest_wall != "y0").sum()))

    q = quantities(d[["Lx", "Ly", "Lz"]], d[["mx", "my", "mz"]], d[["sx", "sy", "sz"]], d.RT60)
    for k, v in q.items():
        if k not in ("room_x", "room_y", "room_z", "rt60"):
            d[k] = v

    # BUT geometry consistency (phase1.md, author decision 2): recomputed, room level
    b = d.dataset == "BUT"
    dev = d.d_meas[b] - d.dist_3d[b]
    med = dev.median()
    d.loc[b, "geom_dev_m"] = dev - med
    d.loc[b, "geom_consistent_pair"] = ((dev - med).abs() <= 0.002 * C_SOUND).astype(float)
    d.loc[b, "geom_share_room"] = d[b].groupby("room").geom_consistent_pair.transform("mean")
    old = pd.read_csv(REPO / "reports/twin-adapt/but_geometry_consistency.csv").set_index("room").share
    new = d[b].groupby("room").geom_share_room.first()
    print(f"BUT consistency: global median {med:.4f} m; max |share - phase1 share| = {(new - old).abs().max():.2g}")

    e = lambda k: (env[k]["min"], env[k]["max"])  # noqa: E731
    inside = lambda x, lim: (x >= lim[0]) & (x <= lim[1])  # noqa: E731
    R = pd.DataFrame(index=d.index)
    R["R1"] = ~d.l_shaped & inside(d.Lx, e("room_x")) & inside(d.Ly, e("room_y"))
    R["R2"] = d.my < d.mic_wall_other_min
    R["R3"] = inside(d.mic_wall_y0, e("mic_wall_y0"))
    R["R4"] = d.mic_side_wall >= e("mic_side_wall")[0]
    R["R5"] = inside(d.mic_z, e("mic_z"))
    R["R6"] = d.src_front > 0
    R["R7"] = d.src_wall_min >= e("src_wall_min")[0]
    R["R8"] = inside(d.src_z, e("src_z"))
    R["R9"] = d.elev_abs <= e("elev_abs")[1]
    R["R10"] = inside(d.dist_h, e("dist_h"))
    R["R11"] = inside(d.Lz, EXT_HEIGHT)
    R["R12"] = inside(d.RT60, EXT_RT60)
    has_pair = d.tree != ""
    R["R13"] = has_pair & (d.pass_2ms == True) & (~b | (d.geom_share_room >= 0.8))  # noqa: E712
    d = pd.concat([d, R.astype(int)], axis=1)
    d.loc[~has_pair, "R13"] = -1  # not evaluated: no pair file
    fails = [[r for r in RULES if v[r] == 0] for v in d[RULES].to_dict("records")]
    d["fails"] = [" ".join(f) for f in fails]
    d["first_fail"] = [f[0] if f else "" for f in fails]
    d["ID"] = [int(not f) for f in fails]
    assert not d.ID[~has_pair].any()
    d["only_R11_R12"] = [int(bool(f) and set(f) <= {"R11", "R12"}) for f in fails]
    d["height_in_corpus"] = inside(d.Lz, e("room_z")).astype(int)
    d["rt60_in_corpus"] = inside(d.RT60, e("rt60")).astype(int)
    EXP.mkdir(exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    out = EXP / "candidates.csv"
    d.to_csv(out, index=False, float_format="%.5g")
    print("csv bytes", out.stat().st_size)
    if out.stat().st_size < 1_000_000:
        shutil.copy(out, REP / "candidates.csv")
    print(d.groupby("dataset").ID.agg(["size", "sum"]))
    print("only R11/R12:", d.only_R11_R12.sum(), "| missing rebuilt:", len(extra))
    print(d[d.dataset == "dEchorate"].groupby("array")[["ID"]].agg(["size", "sum"]))
    print(d[b.values].groupby("room")[["ID"]].agg(["size", "sum"]))
    print(d.groupby(["dataset", "first_fail"]).size())
    print(d.assign(x=d.fails.str.split()).explode("x").groupby(["dataset", "x"]).size())


if __name__ == "__main__":
    main()
