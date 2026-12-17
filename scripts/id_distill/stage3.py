#!/usr/bin/env python3
"""ID-distill stage 3: training data for E1.

  absmax  scripts/twin_adapt/build_pair_files.py unchanged on the HT twins (record only, not used for training)
  pairs   /storage/reie/data/id-distill-pairs/dechorate-HT: the 685 measured ID RIRs (clamped metadata, stage1c/meas_clamped) with their
          HT twins (stage 1b), direct peak at the stored pair's twin sample (see pairs())
  filter  <EXP>/pairs_all.csv (labels, teacher error on the HT twin, drop reasons), per fold <EXP>/e1/f<k>/pairs_train.csv,
          reports/id-distill/e1_folds.json, data gate (B2)
  trees   /storage/reie/data/id-distill-eval/e1/f<k>/{heldout,train}: clamped metadata copies + symlinked measured RIRs
  sigma   <EXP>/sigma_HT.pt: as distill/preflight.py sigma (2000 clips, seed 7, SNR U[5, 20], training speech and noise) on the HT
          twins of all filtered pairs
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
EXP = Path("/storage/reie/experiments/id-distill")
PAIRS = Path("/storage/reie/data/id-distill-pairs/dechorate-HT")
ABSMAX = PAIRS.with_name("dechorate-HT-absmax-unused")
STORED = Path("/storage/reie/data/twin-adapt-pairs/dechorate-arr01/index.csv")
MEAS = EXP / "stage1c/meas_clamped"
HT = EXP / "stage1b/twins/HT"
TREES = Path("/storage/reie/data/id-distill-eval/e1")
CV = REPO / "reports/distill-cv/folds.json"
FOLDS = REPO / "reports/id-distill/e1_folds.json"
REP = REPO / "reports/id-distill/stage3"
THR, MIN_SRC, MIN_PAIRS = 20.0, 3, 10


def absmax():
    """build_pair_files.py unchanged (twin direct peak = abs-max sample). Not used for training: see pairs()."""
    assert not ABSMAX.exists(), ABSMAX
    subprocess.run([sys.executable, "scripts/twin_adapt/build_pair_files.py", "--dataset", "dechorate", "--meas-root", str(MEAS),
                    "--twin-root", str(HT), "--out-root", str(ABSMAX), "--workers", "8"], cwd=REPO, check=True)


def pairs():
    """The steps of build_pair_files.py with the twin's direct peak taken at the stored pair's twin-peak sample. Positions are unchanged, so
    the direct sound is there (stage 1 checked it for every pair outside T6), while the abs-max of an HT twin can be a later reflection.
    rir_dp is cut around the same sample. T6 pairs are not built (dropped from training by the plan)."""
    from scripts.twin_adapt.build_pair_files import DP_HALF, FS, aligned_twin, load_one
    assert not PAIRS.exists(), PAIRS
    st, rows = pd.read_csv(STORED).set_index("rel"), []
    (PAIRS / "twin").mkdir(parents=True)
    t6 = t6_rels()
    for rel in sorted(str(p.parent.relative_to(MEAS)) for p in MEAS.rglob("rotated_metadata.json")):
        rel, meta, wav, m, t, pm, pabs, _, _ = load_one((rel, MEAS, HT, "dechorate"))
        o, rot = st.loc[rel], meta["rotated"]
        pt = int(o.p_twin)
        assert pm == o.p_meas, rel
        parts, name = rel.split("/"), rel.replace("/", "__") + ".npz"
        row = dict(rel=rel, name=name, meas_wav=str(Path(wav).resolve()), p_meas=pm, p_twin=pt, shift_samples=pm - pt, p_twin_absmax=pabs, room=parts[0],
                   mic=parts[1], source=parts[2], excluded=rel in t6, direct_over_max=float(np.abs(t[pt]) / np.abs(t).max()),
                   local_max_ratio=float(np.abs(t[pt]) / np.abs(t[pt - 2:pt + 3]).max()))
        if rel not in t6:
            tgt, row["twin_gain"] = aligned_twin(m, t, pm, pt)
            dp = np.zeros_like(tgt); lo, hi = max(0, pm - DP_HALF), pm + DP_HALF; dp[lo:hi] = tgt[lo:hi]
            assert np.isclose(tgt[pm], m[pm])
            f = PAIRS / "twin" / name
            np.savez(f, rir=m.astype(np.float32)[None, None], rir_target=tgt.astype(np.float32)[None, None], rir_dp=dp.astype(np.float32)[None, None],
                     fs=np.int64(FS), RT60=np.float64(rot["RT60"]), room_sz=np.array([rot[f"room_sz_{a}"] for a in "xyz"], dtype=np.float64),
                     pos_rcv=np.array([[rot[f"mic_{a}"] for a in "xyz"]], dtype=np.float64), pos_src=np.array([[rot[f"source_{a}"] for a in "xyz"]], dtype=np.float64))
            row["twin_path"] = str(f)
        rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(PAIRS / "index.csv", index=False)
    k = d[~d.excluded]
    print(len(d), "pairs,", len(k), "built; direct/max quantiles", k.direct_over_max.quantile([0, .05, .25, .5]).round(3).to_dict(), "| value at the stored sample / local max, min", k.local_max_ratio.min())
    # unchanged pairs must equal the stored files' measured RIR
    for r in k.sample(30, random_state=0).itertuples():
        a, b = np.load(r.twin_path), np.load(st.loc[r.rel].twin_path)
        assert all(np.array_equal(a[q], b[q]) for q in ("rir", "pos_rcv", "pos_src")) and a["room_sz"][2] >= 2.5 and a["RT60"] >= .2


def t6_rels():
    ids = pd.read_csv(REPO / "reports/id-distill/stage1/id_rirs.csv", keep_default_na=False)
    t = set(ids[(ids.dataset == "dEchorate") & (ids.twin_peak_minus_direct_samples.astype(float).abs() > 2)].rel)
    assert len(t) == 20
    return t


def labels(root):
    from scripts.eval_but import load_rotated_but_entries
    key = {str(w.resolve()): str(m.parent.relative_to(root)) for m in root.rglob("rotated_metadata.json") for w in (m.parent / "RIR").glob("*.wav")}
    return pd.DataFrame([{"rel": key[str(Path(e["rir_path"]).resolve())], "angle_deg": float(e["angle_deg"]), "radius_m": float(e["radius_m"])}
                         for e in load_rotated_but_entries(root)])


def counts(d):
    return {f"{s}_{a}": int(n) for (s, a), n in d.groupby(["source", "array"]).size().items()}


def filt():
    from common import pair_table
    from stage1b_tables import load
    x = pd.read_csv(PAIRS / "index.csv")
    st = pd.read_csv(STORED).set_index("rel")
    assert len(x) == 685 and x.excluded.sum() == 20
    x["array"] = x.mic.str[:2]
    x = x.merge(labels(MEAS), on="rel", validate="one_to_one")
    old = pair_table(["S0", "S1", "S2", "S3", "S6", "S7"]).set_index("rel")
    j = x[x.rel.isin(old.index)].set_index("rel")
    assert len(j) == len(old) and np.allclose(j.angle_deg, old.angle_deg[j.index]) and np.allclose(j.radius_m, old.radius_m[j.index]), "labels differ"
    x["stored_shift"] = x.rel.map(st.shift_samples); x["stored_p_meas"] = x.rel.map(st.p_meas); x["stored_p_twin"] = x.rel.map(st.p_twin)
    pred = load("HT").groupby("rel").pred_angle_deg.median()
    x["teacher_pred"] = x.rel.map(pred); assert x.teacher_pred.notna().all()
    x["teacher_err"] = (x.teacher_pred - x.angle_deg).abs()
    t6 = t6_rels()
    x["drop_teacher"] = x.teacher_err > THR; x["drop_t6"] = x.rel.isin(t6)
    x["kept"] = ~(x.drop_teacher | x.drop_t6)
    assert (x.shift_samples == x.stored_shift).all()
    ab = pd.read_csv(ABSMAX / "index.csv").set_index("rel")
    x["absmax_shift"] = x.rel.map(ab.shift_samples); x["absmax_excluded"] = x.rel.map(ab.excluded)
    x["absmax_not_direct"] = (x.p_twin_absmax - x.stored_p_twin).abs() > 2
    x.to_csv(EXP / "pairs_all.csv", index=False)
    REP.mkdir(parents=True, exist_ok=True)
    dif = x[x.absmax_shift != x.stored_shift]
    dif[["rel", "stored_shift", "absmax_shift", "p_meas", "stored_p_twin", "p_twin_absmax", "direct_over_max", "absmax_excluded", "drop_t6", "drop_teacher", "kept"]].to_csv(
        REP / "shift_differences.csv", index=False, float_format="%.3f")
    n6 = x[~x.drop_t6]
    print("abs-max rule: shifts differing", len(dif), "| non-T6 with abs-max not direct", int(n6.absmax_not_direct.sum()), counts(n6[n6.absmax_not_direct]),
          "| of them kept", int((n6.absmax_not_direct & n6.kept).sum()), counts(n6[n6.absmax_not_direct & n6.kept]),
          "| failing the 2 ms check", int(x.absmax_excluded.sum()), "of them kept", int((x.absmax_excluded.astype(bool) & x.kept).sum()))
    print("teacher > 20:", int(x.drop_teacher.sum()), "| T6:", int(x.drop_t6.sum()), "| both:", int((x.drop_teacher & x.drop_t6).sum()), "| kept", int(x.kept.sum()))
    fj, ok = json.loads(CV.read_text()), True
    out = {"source": "reports/distill-cv/folds.json", "teacher": "locked best.tar on the HT twin, per-RIR median of 20 clips", "threshold_deg": THR,
           "kept_all": counts(x[x.kept]), "dropped_all": counts(x[~x.kept]), "folds": []}
    for f in fj["folds"]:
        c = x[~x.source.isin(f["heldout"])]
        k = c[c.kept]
        assert not set(k.source) & set(f["heldout"])
        good = {a: [s for s, n in k[k.array == a].source.value_counts().sort_index().items() if n >= MIN_PAIRS] for a in ("A0", "A1")}
        g = all(len(v) >= MIN_SRC for v in good.values()); ok &= g
        o = EXP / f"e1/f{f['fold']}"; o.mkdir(parents=True, exist_ok=True)
        k.sort_values("name").to_csv(o / "pairs_train.csv", index=False)
        h = x[x.source.isin(f["heldout"])]
        pos = {a: int((h[h.array == a].groupby(["room", "mic"]).source.nunique() == 2).sum()) for a in ("A0", "A1")}
        mics = {a: int(h[h.array == a].groupby(["room", "mic"]).source.nunique().loc[lambda v: v == 2].reset_index().mic.nunique()) for a in ("A0", "A1")}
        out["folds"].append({"fold": f["fold"], "heldout": f["heldout"], "train": sorted(k.source.unique()), "kept": len(k), "dropped": len(c) - len(k),
                             "kept_by_source_array": counts(k), "dropped_by_source_array": counts(c[~c.kept]), "cv_kept": f["train_pairs"]["kept"],
                             "cv_kept_by_source_array": f["train_pairs"]["kept_by_source_array"], "sources_with_10_pairs": good, "gate": g,
                             "test_rirs": counts(h), "positions_with_both_heldout": pos, "microphones_with_both_heldout": mics})
    out["data_gate"] = ok
    FOLDS.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print("DATA GATE", "PASS" if ok else "FAIL")


def trees():
    x = pd.read_csv(EXP / "pairs_all.csv")
    for f in json.loads(FOLDS.read_text())["folds"]:
        tr = pd.read_csv(EXP / f"e1/f{f['fold']}/pairs_train.csv")
        for name, rels in (("heldout", x[x.source.isin(f["heldout"])].rel), ("train", tr.rel)):
            o = TREES / f"f{f['fold']}" / name
            for r in rels:
                (o / r).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(MEAS / r / "rotated_metadata.json", o / r / "rotated_metadata.json")
                if not (o / r / "RIR").exists():
                    os.symlink((MEAS / r / "RIR").resolve(), o / r / "RIR")
            # metadata swap between the arrays needs the matching microphone of the other array in the same room
            g = {"/".join(r.split("/")[:2]) for r in rels}
            sw = lambda q: q.replace("A0_M", "A1_M")[:-2] + f"{int(q[-2:]) + 5:02d}" if "A0_" in q else q.replace("A1_M", "A0_M")[:-2] + f"{int(q[-2:]) - 5:02d}"  # noqa: E731
            print(o, len(rels), "positions without swap donor:", sorted(q for q in g if sw(q) not in g) if name == "heldout" else "-")


def sigma(dev="cuda:0", n=2000, batch=8):
    import torch
    from torch.amp import autocast
    from common import LOCKED, TRAIN_NOISE, TRAIN_SPEECH, PairDataset, Taps, build_model, collate, features, load_state, transform
    x = pd.read_csv(EXP / "pairs_all.csv"); x = x[x.kept].sort_values("name").reset_index(drop=True)
    tf, m = transform(), build_model(False)
    load_state(m, LOCKED); m = m.to(dev).eval(); taps = Taps(m)
    ds = PairDataset(x, TRAIN_SPEECH, TRAIN_NOISE, seed=7)
    dl = torch.utils.data.DataLoader(range(n), batch_size=batch, num_workers=2, prefetch_factor=1, collate_fn=lambda b: collate([ds[i] for i in b]))
    zs = zq = hs = hq = nz = nh = 0
    with torch.no_grad():
        for xt, xs, rp, a, r, k in dl:
            with autocast(dtype=torch.float16, device_type="cuda"):
                m(features(tf, xt.to(dev)), room_params=rp.to(dev))
            z, H = taps.z.double(), taps.H.double()
            zs, zq, nz = zs + z.sum(0), zq + (z * z).sum(0), nz + z.shape[0]
            hs, hq, nh = hs + H.sum((0, 1, 2)), hq + (H * H).sum((0, 1, 2)), nh + H.shape[0] * H.shape[1] * H.shape[2]
    sd = ((zq / nz - (zs / nz) ** 2).clamp_min(0)).sqrt().float().cpu()
    sc = ((hq / nh - (hs / nh) ** 2).clamp_min(0)).sqrt().float().cpu()
    torch.save({"sigma_d": sd, "sigma_c": sc, "n_clips": nz, "seed": 7, "n_pairs": len(x), "H_shape_FTC": list(H.shape[1:])}, EXP / "sigma_HT.pt")
    o = torch.load("/storage/reie/experiments/distill/sigma.pt")
    res = {"n_clips": int(nz), "n_pairs": len(x), **{f"{k}_{q}": float(getattr(v, q)()) for k, v in (("sigma_d", sd), ("sigma_c", sc)) for q in ("min", "median", "max")},
           "ratio_to_pilot_d": [float(q) for q in torch.quantile(sd / o["sigma_d"], torch.tensor([0., .5, 1.]))],
           "ratio_to_pilot_c": [float(q) for q in torch.quantile(sc / o["sigma_c"], torch.tensor([0., .5, 1.]))]}
    (EXP / "sigma_HT.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"absmax": absmax, "pairs": pairs, "filter": filt, "trees": trees, "sigma": sigma}[c]()
