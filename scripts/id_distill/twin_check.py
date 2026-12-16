#!/usr/bin/env python3
"""ID-distill stage 1.3: were the twins simulated exactly like the corpus RIRs? (checks only; nothing is written to a data tree)

 a) metadata of every twin = metadata of its measured sample (rotated block).
 b) replay of gen_dechorate_twin_rirs.py (rng seed 2024, sorted samples) in memory for every sample: gives the reflection
    coefficients used, the Sabine fit error, and for every ID twin the max difference to the stored twin.wav.
 c) corpus: N random training RIRs re-simulated in memory with the stored beta; max difference to the stored npz.
 d) same RIR through the twin script's path (float64 positions, peak normalisation, 16-bit wav) against the stored corpus RIR.
 e) absorption ratios alpha_i / max(alpha) of corpus and twins.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset.gen_rir import generate_rir_gpu  # noqa: E402
from envelope import CORPUS, EXP  # noqa: E402
from scripts.gen_dechorate_twin_rirs import solve_beta  # noqa: E402

DATA = Path("/storage/reie/data")
FS = 16000


def geom(r):
    L = np.array([r["room_sz_x"], r["room_sz_y"], r["room_sz_z"]], dtype=np.float64)
    m = np.array([r["mic_x"], r["mic_y"], r["mic_z"]], dtype=np.float64)
    s = np.array([r["source_x"], r["source_y"], r["source_z"]], dtype=np.float64)
    return L, np.clip(m, .01, L - .01), np.clip(s, .01, L - .01), float(r["RT60"]), m, s


def sim(L, s, m, rt, beta):
    return np.asarray(generate_rir_gpu(room_sz=L, pos_src=s[None], pos_rcv=m[None], RT60=rt, fs=FS, att_diff=None, beta=beta)[0, 0])


def ratios(beta):
    al = 1 - np.asarray(beta, dtype=np.float64) ** 2
    return al / al.max(), al


def main():
    cand = pd.read_csv(EXP / "candidates.csv")
    ids = {t: set(g.rel) for t, g in cand[cand.ID == 1].groupby("tree")}
    res = {}
    for tree in ("dechorate-arr01", "dechorate-arrX", "but-all"):
        root, troot = DATA / tree, DATA / f"{tree}-twin/exact"
        mps = sorted(root.rglob("rotated_metadata.json"))
        rng = np.random.default_rng(2024)
        n_meta, clip, err, rat, amax, dif, nlen, rel_err = 0, 0, [], [], [], [], 0, []
        rows = []
        for mp in mps:
            rel = str(mp.parent.relative_to(root))
            r = json.loads(mp.read_text())["rotated"]
            tr = json.loads((troot / rel / "rotated_metadata.json").read_text())
            n_meta += any(tr["rotated"][k] != r[k] for k in r if k in tr["rotated"] and not isinstance(r[k], str))
            L, m, s, rt, m0, s0 = geom(r)
            clip += bool((m != m0).any() or (s != s0).any())
            beta, e = solve_beta(L, rt, rng)
            e = float(np.ravel(e)[0])
            q, al = ratios(beta)
            rat.append(q); amax.append(al.max()); err.append(e)
            S = np.array([L[1]*L[2], L[1]*L[2], L[0]*L[2], L[0]*L[2], L[0]*L[1], L[0]*L[1]])
            rows.append((rel, rt, 0.161 * L.prod() / (al * S).sum(), abs(tr["twin"]["t60_fit_error"] - e)))
            if rel in ids.get(tree, ()):
                h = sim(L, s, m, rt, beta)
                h = h / np.abs(h).max()
                w, fs = sf.read(troot / rel / "RIR/twin.wav", dtype="float64")
                assert fs == FS
                nlen += len(w) != len(h)
                k = min(len(w), len(h))
                dif.append(np.abs(w[:k] - h[:k]).max())
        d = pd.DataFrame(rows, columns=["rel", "rt", "sab", "errdiff"])
        rat = np.array(rat)
        out = dict(n=len(mps), metadata_differs=n_meta, position_clipped=clip, fit_err_max_s=max(err), fit_err_gt_1ms=int((np.array(err) > 1e-3).sum()),
                   replay_vs_stored_fit_err_max=float(d.errdiff.max()), sabine_rt60_max_abs_diff_s=float((d.sab - d.rt).abs().max()),
                   alpha_ratio_min=float(rat.min()), alpha_max=float(max(amax)), alpha_ratio_mean=float(rat.mean()),
                   n_id_resimulated=len(dif), id_max_abs_diff_to_wav=float(max(dif)) if dif else None,
                   id_n_diff_gt_1e_3=int((np.array(dif) > 1e-3).sum()), id_median_diff=float(np.median(dif)) if dif else None, length_mismatch=nlen,
                   wav_subtype=sf.info(troot / rows[0][0] / "RIR/twin.wav").subtype)
        res[tree] = out
        print(tree, json.dumps(out), flush=True)
    c = np.load(CORPUS / "rir_cfg.npz", allow_pickle=True)["rir_pars"]
    R = np.array([ratios(p["beta"])[0] for p in c[:100000]])
    A = np.array([ratios(p["beta"])[1].max() for p in c[:100000]])
    sab = []
    for p in c[:100000]:
        L, al = np.array(p["room_sz"]), 1 - np.asarray(p["beta"], dtype=np.float64) ** 2
        S = np.array([L[1]*L[2], L[1]*L[2], L[0]*L[2], L[0]*L[2], L[0]*L[1], L[0]*L[1]])
        sab.append(0.161 * L.prod() / (al * S).sum() - p["RT60"])
    sab = np.abs(sab)
    d1, d2, dpk, dps = [], [], [], []
    for i in np.random.default_rng(1).choice(100000, 100, replace=False):
        p = c[i]
        z = np.load(CORPUS / "train" / f"{p['index']}.npz", allow_pickle=True)
        ref = z["rir"][0, 0].astype(np.float64)
        L, s, m = p["room_sz"], np.array(p["pos_src"]), np.array(p["pos_rcv"])
        a = np.asarray(generate_rir_gpu(L, s, m, p["RT60"], FS, att_diff=None, beta=np.array(p["beta"]))[0, 0])
        pk = np.abs(ref).max()
        d1.append(np.abs(a - ref).max() / pk if len(a) == len(ref) else np.inf)
        b = sim(np.array(L, dtype=np.float64), s[0].astype(np.float64), m[0].astype(np.float64), p["RT60"], np.array(p["beta"]))
        b = b / np.abs(b).max()
        buf = io.BytesIO(); sf.write(buf, b.astype(np.float32), FS, format="WAV"); buf.seek(0)
        b, _ = sf.read(buf, dtype="float64")
        d2.append(np.abs(b - ref / pk).max() if len(b) == len(ref) else np.inf)
        dp = z["rir_dp"][0, 0].astype(np.float64)
        # direct-path target: pair files cut +-2 ms around the peak; corpus simulates it
        j = int(np.abs(ref).argmax()); cut = np.zeros(len(ref)); cut[max(0, j - 32):j + 32] = ref[max(0, j - 32):j + 32]
        n = max(len(dp), len(cut)); x, y = np.zeros(n), np.zeros(n); x[:len(dp)] = dp; y[:len(cut)] = cut
        dpk.append(int(np.abs(dp).argmax()) == j); dps.append(((x - y) ** 2).sum() / (x ** 2).sum())
    res["corpus"] = dict(alpha_ratio_min=float(R.min()), alpha_ratio_mean=float(R.mean()), alpha_max=float(A.max()), sabine_rt60_max_abs_diff_s=float(sab.max()),
                         sabine_diff_gt_1ms_share=float((sab > 1e-3).mean()),
                         n_resim=100, resim_max_rel_diff=float(max(d1)), twin_path_max_rel_diff=float(max(d2)), rir_dtype=str(z["rir"].dtype),
                         dp_peak_same_share=float(np.mean(dpk)), dp_cut_vs_sim_rel_energy_diff_median=float(np.median(dps)), dp_rel_energy_diff_max=float(max(dps)))
    print("corpus", json.dumps(res["corpus"]))
    (EXP / "twin_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
