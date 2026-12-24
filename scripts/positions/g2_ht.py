#!/usr/bin/env python3
"""QUEUE 24b: HT twins for dEchorate arrays A2-A5 (group G2 of K-more), made like the A0/A1 HT twins.

  twins  stage 1b.2 procedure (scripts/id_distill/resim_twins.py): replay of gen_dechorate_twin_rirs.py (rng 2024, sorted samples of the whole arrX tree) gives each
         stored twin's accepted absorption weights; same draw and positions, room height max(h, 2.5 m) and RT60 max(RT60, 0.2 s), reflection coefficients solved again.
         Written to /storage/reie/data/dechorate-arrX-twin/HT for the 1 455 pairs that passed the 2 ms rule. Control: the unchanged twin is re-simulated too and
         compared with the stored wav (not written).
  pairs  stage 3 procedure (scripts/id_distill/stage3.py pairs()): direct peak of the HT twin at the stored pair's twin sample (positions unchanged), same alignment,
         gain and direct-path cut; /storage/reie/data/positions-pairs/arrX-HT. The 2 ms rule is not applied again.
  check  100 pairs: room parameters of the pair file (MyDataset._extract_room_params) against those of the twin's metadata and of the clamped original metadata
         -> reports/positions/K_G2_HT.md

GPU work is sequential; file writes and reads (network storage) run in threads.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/id_distill"), str(REPO / "scripts/distill"), str(REPO)]
DATA = Path("/storage/reie/data")
TREE, EXACT, HT = DATA / "dechorate-arrX", DATA / "dechorate-arrX-twin/exact", DATA / "dechorate-arrX-twin/HT"
STORED = DATA / "twin-adapt-pairs/dechorate-arrX/index.csv"
OUT = DATA / "positions-pairs/arrX-HT"
REP = REPO / "reports/positions"
HMIN, TMIN, N = 2.5, 0.2, 1455


def kept():
    x = pd.read_csv(STORED)
    x = x[~x.excluded.astype(bool)].reset_index(drop=True)
    assert len(x) == N
    return x


def twins():
    from dataset.gen_rir import beta_SabineEstimation
    from resim_twins import draw
    from twin_check import FS, geom, sim
    assert not HT.exists(), HT
    keep, rng, rows = set(kept().rel), np.random.default_rng(2024), []
    rels = sorted(TREE.rglob("rotated_metadata.json"))
    rels = [str(p.parent.relative_to(TREE)) for p in rels]
    with ThreadPoolExecutor(16) as ex:
        load = lambda r: (json.loads((EXACT / r / "rotated_metadata.json").read_text()), sf.read(EXACT / r / "RIR/twin.wav")[0] if r in keep else None)  # noqa: E731
        stored = list(ex.map(load, rels))

        def write(rel, x, meta):
            d = HT / rel
            (d / "RIR").mkdir(parents=True, exist_ok=True)
            sf.write(str(d / "RIR/twin.wav"), x.astype(np.float32), FS)
            (d / "rotated_metadata.json").write_text(json.dumps(meta, indent=2))
        jobs = []
        for rel, (meta, wav) in zip(rels, stored):
            L, m, s, rt, _, _ = geom(meta["rotated"])
            w, beta, e = draw(L, rt, rng)  # every sample of the tree, to keep the rng in step
            assert e == meta["twin"]["t60_fit_error"], rel
            if rel not in keep:
                continue
            h = sim(L, s, m, rt, beta); h = h / np.abs(h).max()
            ctl = float(np.abs(h - wav).max()) if len(h) == len(wav) else np.inf
            L2, rt2 = L.copy(), max(rt, TMIN)
            L2[2] = max(L[2], HMIN)
            b2, e2 = beta_SabineEstimation(L2, rt2, abs_weights=list(w))
            e2 = float(np.ravel(e2)[0])
            x = sim(L2, s, m, rt2, b2); x = x / np.abs(x).max()
            assert np.isfinite(x).all(), rel
            mt = json.loads(json.dumps(meta))
            mt["rotated"].update(room_sz_z=float(L2[2]), RT60=rt2, volume=float(L2.prod()))
            mt["twin"].update(variant="HT (QUEUE 24b, as stage 1b.2)", t60_fit_error=e2, gpuRIR_T60=rt2, abs_weights=w)
            jobs.append(ex.submit(write, rel, x, mt))
            rows.append(dict(rel=rel, height=L2[2], height_orig=L[2], RT60=rt2, RT60_orig=rt, fit_err=e2, fit_err_stored=e, control=ctl, direct_sample=np.linalg.norm(s - m) / 343. * FS))
        for j in jobs:
            j.result()
    d = pd.DataFrame(rows)
    assert len(d) == N
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "resim_index.csv", index=False)
    print(d.describe().to_string(), flush=True)


def pairs():
    from scripts.eval_but import load_rotated_but_entries
    from scripts.twin_adapt.build_pair_files import DP_HALF, FS, aligned_twin, load_one
    st = kept().set_index("rel")
    lab = {str(Path(e["rir_path"]).parent.parent.relative_to(TREE.resolve())): (float(e["angle_deg"]), float(e["radius_m"])) for e in load_rotated_but_entries(TREE)}
    ri = pd.read_csv(OUT / "resim_index.csv").set_index("rel")
    (OUT / "twin").mkdir(parents=True, exist_ok=True)

    def one(rel):
        o = st.loc[rel]
        _, meta, wav, m, t, pm, pabs, _, _ = load_one((rel, TREE, HT, "dechorate"))
        rot, pt = json.loads((HT / rel / "rotated_metadata.json").read_text())["rotated"], int(o.p_twin)
        assert pm == o.p_meas, rel
        tgt, gain = aligned_twin(m, t, pm, pt)
        dp = np.zeros_like(tgt); lo, hi = max(0, pm - DP_HALF), pm + DP_HALF; dp[lo:hi] = tgt[lo:hi]
        assert np.isclose(tgt[pm], m[pm]), rel
        f = OUT / "twin" / o["name"]
        new = dict(rir=m.astype(np.float32)[None, None], rir_target=tgt.astype(np.float32)[None, None], rir_dp=dp.astype(np.float32)[None, None], fs=np.int64(FS), RT60=np.float64(rot["RT60"]),
                   room_sz=np.array([rot[f"room_sz_{a}"] for a in "xyz"], dtype=np.float64), pos_rcv=np.array([[rot[f"mic_{a}"] for a in "xyz"]], dtype=np.float64),
                   pos_src=np.array([[rot[f"source_{a}"] for a in "xyz"]], dtype=np.float64))
        with np.load(o.twin_path) as b:
            assert all(np.array_equal(new[q], b[q]) for q in ("rir", "pos_rcv", "pos_src")) and np.array_equal(new["room_sz"][:2], b["room_sz"][:2]), rel
        np.savez(f, **new)
        return dict(rel=rel, name=o["name"], room=o.room, mic=o.mic, source=o.source, twin_path=str(f), angle_deg=lab[rel][0], radius_m=lab[rel][1], height_orig=ri.loc[rel, "height_orig"],
                    rt60_orig=ri.loc[rel, "RT60_orig"], group="G2", p_meas=pm, p_twin=pt, p_twin_absmax=pabs, shift_samples=pm - pt, twin_gain=gain,
                    direct_over_max=float(np.abs(t[pt]) / np.abs(t).max()), stored_peak_minus_direct=pt - ri.loc[rel, "direct_sample"])
    with ThreadPoolExecutor(16) as ex:
        d = pd.DataFrame(list(ex.map(one, sorted(st.index))))
    assert len(d) == N and np.isfinite(d.twin_gain).all()
    d.to_csv(OUT / "index.csv", index=False)
    print(d[["shift_samples", "twin_gain", "direct_over_max", "stored_peak_minus_direct"]].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).to_string(), flush=True)


def check():
    from dataset.dataset_RecRIR import MyDataset
    from scripts.eval_but import compute_room_params_from_row, load_rotated_but_entries
    d, ri = pd.read_csv(OUT / "index.csv"), pd.read_csv(OUT / "resim_index.csv")
    ent = {str(Path(e["rir_path"]).parent.parent.relative_to(HT.resolve())): e for e in load_rotated_but_entries(HT)}
    ds = MyDataset.__new__(MyDataset)
    ds.use_room_conditioning, ds._rt60_min, ds._rt60_max, ds._room_sz_max = True, .1, 1.5, 15.
    ds._log_vol_min, ds._log_vol_max = float(np.log(10.)), float(np.log(1000.))
    dif_rp, dif_md, dif_sim = 0., 0., 0.
    for r in d.sample(100, random_state=0).itertuples():
        with np.load(r.twin_path) as z:
            dif_rp = max(dif_rp, float((ds._extract_room_params(z) - compute_room_params_from_row(ent[r.rel])).abs().max()))
            o, tw = json.loads((TREE / r.rel / "rotated_metadata.json").read_text())["rotated"], json.loads((HT / r.rel / "rotated_metadata.json").read_text())
            want = np.array([o["room_sz_x"], o["room_sz_y"], max(o["room_sz_z"], HMIN), max(o["RT60"], TMIN), *[o[f"mic_{a}"] for a in "xyz"], *[o[f"source_{a}"] for a in "xyz"]])
            have = np.array([*z["room_sz"], float(z["RT60"]), *z["pos_rcv"][0], *z["pos_src"][0]])
            dif_md = max(dif_md, float(np.abs(want - have).max()))
            dif_sim = max(dif_sim, abs(tw["twin"]["gpuRIR_T60"] - want[3]), abs(tw["rotated"]["room_sz_z"] - want[2]))
    ok = dif_rp == dif_md == dif_sim == 0
    moved = d[(d.p_twin_absmax - d.p_twin).abs() > 2]
    nd = d[d.stored_peak_minus_direct.abs() > 2]
    q = lambda s, p: f"{s.quantile(p):.3f}"  # noqa: E731
    by = d.assign(array=d.mic.str[:2]).pivot_table(index="array", columns="source", values="rel", aggfunc="size", fill_value=0)
    cnt = lambda x: ", ".join(f"{k} {v}" for k, v in x.source.value_counts().sort_index().items()) or "none"  # noqa: E731
    o = ["# K group G2: HT twins for dEchorate arrays A2–A5 (QUEUE 24b)\n",
         f"**Check {'PASS' if ok else 'FAIL'}** (100 random pairs, `random_state=0`): max |diff| of the 7 room parameters, pair file (`MyDataset._extract_room_params`) against the twin's metadata: {dif_rp:g}; "
         f"room size, RT60 and positions in the pair file against the clamped original metadata: {dif_md:g}; height and RT60 used for the simulation against the clamped metadata: {dif_sim:g}.\n",
         f"- **Pairs: {len(d)}**, the same A2–A5 pairs that passed the 2 ms rule with the stored twins; the rule was not applied again.",
         f"- **Clamps:** height {', '.join(f'{v:g}' for v in sorted(ri.height_orig.unique()))} → {', '.join(f'{v:g}' for v in sorted(ri.height.unique()))} m (all pairs); RT60 below 0.2 s → 0.2 s for {int((ri.RT60_orig < TMIN).sum())} pairs. "
         "Microphone-to-wall distance unchanged.",
         f"- **Same draws as the stored twins:** the unchanged twin, re-simulated with the replayed absorption weights, differs from the stored wav by at most {ri.control.max():.2g} (peak-normalised; {int((ri.control > 1e-3).sum())} of {len(ri)} above 1e-3).",
         f"- **RT60 fit error (Sabine):** HT max {ri.fit_err.max():.2g} s; stored max {ri.fit_err_stored.max():.2g} s.",
         f"- **Alignment as in stage 3:** direct peak of the HT twin at the stored pair's twin sample. In {len(moved)} pairs the HT twin's largest sample is more than 2 samples away from it, a reflection ({cnt(moved)}); "
         f"direct / largest sample: median {q(d.direct_over_max, .5)}, 5 % quantile {q(d.direct_over_max, .05)}, min {d.direct_over_max.min():.3f}.",
         f"- **Stored twin peak against the geometric direct sound** (distance / 343 m/s): more than 2 samples away in {len(nd)} pairs ({cnt(nd)}). A0/A1 pairs of this kind (T6) were dropped in stage 3; here the pairs are kept, because the queue "
         "fixes the same 1 455 pairs.\n", "## Pairs per array and loudspeaker\n",
         "| array | " + " | ".join(by.columns) + " |", "|---" * (len(by.columns) + 1) + "|", *["| " + a + " | " + " | ".join(str(int(v)) for v in r) + " |" for a, r in zip(by.index, by.values)], "",
         "## Files\n", f"- Twins: `{HT}`; pairs and `index.csv`: `{OUT}`.", "- Code: `scripts/positions/g2_ht.py twins pairs check`; K-more reads this index (`scripts/positions/k.py`).",
         "- `positions-pairs/arrX-clamped` (stored twins, clamped metadata) is superseded; no run used it.", ""]
    (REP / "K_G2_HT.md").write_text("\n".join(o))
    print("\n".join(o))
    assert ok


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"twins": twins, "pairs": pairs, "check": check}[c]()
