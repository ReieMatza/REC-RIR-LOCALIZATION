#!/usr/bin/env python3
"""F0: the SoundSpaces training corpus (plan reports/soundspaces/EXPERIMENTS_SS_FINETUNE.md).

  select   (project venv) 20 000 indices of the locked TRAINING list, then one scattering value per RIR from U[0, 0.6], both from default_rng(101)
           in this order; geometry from the locked rir_cfg.npz -> <CORPUS>/geometry.npz; the lists and label csv are written by "lists".
  render   (.venv_soundspaces) <CORPUS>/train/<index>.npz with the keys of the locked corpus. Absorption 0.75 (1 - beta^2), SS1/SS2 corrections
           (scripts/soundspaces/render.parts), engine default ray counts, diffraction on (as SS2 for scattering > 0; adds nothing in an empty box).
           rir = direct + indirect / sqrt(pi), rir_dp = the same direct render. Both are divided by max|rir| before the cast to float16 (the trainer
           divides both by max|rir| anyway); lengths as the locked file: rir ceil(RT60 fs) rounded up to even, rir_dp 1600. Skips existing files.
  lists    (project venv) ss-train-rir.txt, rir_localization.csv (labels copied from the locked csv), and for F-mix: fmix-train-rir.txt = the
           100 000 locked paths once + the 20 000 SoundSpaces paths five times, so a uniform draw is half locked, half SoundSpaces;
           fmix_localization.csv = both label tables.
  check    (project venv) the F0 checks -> reports/soundspaces/F/f0_checks.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/soundspaces"))
NAME = "rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033"
SRC = Path("/storage/reie/data/rec-rir") / NAME
CORPUS = Path("/storage/reie/data/soundspaces/corpus")
TRAIN_LIST = REPO / "config" / NAME / "reie-train-rir.txt"
N, K, SEED, FS = 20000, .75, 101, 16000


def n_samples(rt):
    n = int(np.ceil(rt * FS)); return n + n % 2


def select():
    lines = [l.strip() for l in open(TRAIN_LIST) if l.strip()]; assert len(lines) == 100000
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(lines), N, replace=False); scat = rng.uniform(0, .6, N)
    ids = np.array([int(Path(lines[i]).stem) for i in pick]); assert ids.max() < 100000 and len(set(ids)) == N
    pars = np.load(SRC / "rir_cfg.npz", allow_pickle=True)["rir_pars"]
    P = [pars[i] for i in ids]; assert all(p["index"] == i for p, i in zip(P, ids))
    for j in np.random.default_rng(0).choice(N, 200, replace=False):  # the cfg and the formula for the length match the stored files
        d = np.load(SRC / "train" / f"{ids[j]}.npz"); p = P[j]
        assert float(d["RT60"]) == p["RT60"] and (d["room_sz"] == p["room_sz"]).all() and (d["pos_src"] == p["pos_src"]).all() and (d["pos_rcv"] == p["pos_rcv"]).all()
        assert d["rir"].shape == (1, 1, n_samples(p["RT60"])) and d["rir_dp"].shape == (1, 1, 1600), ids[j]
    (CORPUS / "train").mkdir(parents=True, exist_ok=True)
    np.savez(CORPUS / "geometry.npz", index=ids, scattering=scat, RT60=np.array([p["RT60"] for p in P]), room_sz=np.array([p["room_sz"] for p in P], np.float64),
             pos_src=np.array([p["pos_src"] for p in P], np.float32), pos_rcv=np.array([p["pos_rcv"] for p in P], np.float32), beta=np.array([p["beta"] for p in P], np.float32))
    print("selected", N, "first", ids[:5], "scattering", scat.min(), scat.max())


def one(r):
    import render as R
    dst = CORPUS / "train" / f"{r['index']}.npz"
    if dst.exists():
        return None
    L, s, m, n = r["room_sz"], r["pos_src"][0], r["pos_rcv"][0], n_samples(r["RT60"])
    rec = dict(Lx=L[0], Ly=L[1], Lz=L[2], sx=s[0], sy=s[1], sz=s[2], mx=m[0], my=m[1], mz=m[2], n_twin=max(n, 1600))
    al = [float(min(1., K * (1 - np.float64(b) ** 2))) for b in r["beta"]]
    D, I = R.parts(rec, float(r["scattering"]), 1, alpha=al, threads=1, rays={})
    h = (D + R.CAL * I)[:n]; g = np.abs(h).max(); lag = np.abs(D[:1600]).argmax() / FS * 1e3 - np.linalg.norm(s.astype(float) - m) / 343e-3
    assert np.isfinite(h).all() and g > 0 and np.abs(D[:1600]).max() > 0, r["index"]
    tmp = dst.with_name(f".{r['index']}.tmp.npz")
    np.savez_compressed(tmp, fs=FS, RT60=r["RT60"], room_sz=L, pos_src=r["pos_src"], pos_rcv=r["pos_rcv"], pos_noise=np.array([], np.float32),
                        rir=(h / g).astype(np.float16)[None, None], rir_dp=(D[:1600] / g).astype(np.float16)[None, None], rir_noise=None,
                        scattering=r["scattering"], absorption=np.array(al), scale=g)
    os.replace(tmp, dst)
    return lag


def render(limit=None):
    from multiprocessing import Pool
    import rlr
    d = rlr.defaults(); print("engine defaults", {k: d[k] for k in ("indirectRayCount", "sourceRayCount", "directRayCount", "indirectRayDepth", "sourceRayDepth", "maxDiffractionOrder")}, flush=True)
    g = dict(np.load(CORPUS / "geometry.npz")); recs = [{k: g[k][i] for k in g} for i in range(len(g["index"]))][:limit]
    t0, bad, new = time.time(), 0, 0
    with Pool(int(os.environ.get("PROCS", 20))) as p:
        for i, lag in enumerate(p.imap_unordered(one, recs, chunksize=4)):
            new += lag is not None; bad += lag is not None and abs(lag) > .25
            if i % 500 == 499:
                print(i + 1, f"{time.time() - t0:.0f} s", "direct sound off by > 0.25 ms:", bad, flush=True)
    print("RENDER DONE", len(recs), "new", new, f"{time.time() - t0:.0f} s, direct sound off by > 0.25 ms: {bad}")


def lists():
    ids = np.load(CORPUS / "geometry.npz")["index"]; have = {p.name for p in os.scandir(CORPUS / "train")}
    assert all(f"{i}.npz" in have for i in ids) and len(have) == N, len(have)
    ss = [f"{CORPUS}/train/{i}.npz" for i in sorted(ids)]
    (CORPUS / "ss-train-rir.txt").write_text("\n".join(ss) + "\n")
    locked = [l.strip() for l in open(TRAIN_LIST) if l.strip()]
    (CORPUS / "fmix-train-rir.txt").write_text("\n".join(locked + ss * 5) + "\n")
    rows = (SRC / "rir_localization.csv").read_text().splitlines(); lab = {}
    for r in rows[1:]:
        p, rest = r.split(",", 1); q = Path(p)
        if q.parent.name == "train":
            lab[int(q.stem)] = rest
    new = [f"{CORPUS}/train/{i}.npz,{lab[i]}" for i in sorted(ids)]
    (CORPUS / "rir_localization.csv").write_text("\n".join([rows[0]] + new) + "\n")
    (CORPUS / "fmix_localization.csv").write_text("\n".join(rows + new) + "\n")
    print("lists", len(locked), len(ss), "labels", len(new))


def check():
    from rirstats import arrival, t20
    g = np.load(CORPUS / "geometry.npz"); pick = np.sort(np.random.default_rng(SEED + 1).choice(N, 100, replace=False))
    a, b, lag, lagr = [], [], [], []
    for j in pick:
        i, rt = g["index"][j], g["RT60"][j]; d = np.load(CORPUS / "train" / f"{i}.npz"); s = np.load(SRC / "train" / f"{i}.npz")
        assert d["rir"].dtype == d["rir_dp"].dtype == np.float16
        for k in ("RT60", "room_sz", "pos_src", "pos_rcv"):
            assert (d[k] == s[k]).all(), (i, k)
        assert d["rir"].shape == s["rir"].shape and d["rir_dp"].shape == s["rir_dp"].shape, i
        h, dp, hs = (x[0, 0].astype(np.float64) for x in (d["rir"], d["rir_dp"], s["rir"]))
        t = float(np.linalg.norm(g["pos_src"][j][0].astype(float) - g["pos_rcv"][j][0])) / 343 * FS
        a.append(t20(h, t) / rt); b.append(t20(hs, t) / rt); lag.append(arrival(dp) - t / FS * 1e3)
        lagr.append(arrival(s["rir_dp"][0, 0].astype(np.float64)) - t / FS * 1e3)
    q = lambda v: dict(zip(("q25", "median", "q75"), map(float, np.quantile(v, [.25, .5, .75]))))  # noqa: E731
    size = sum(p.stat().st_size for p in os.scandir(CORPUS / "train"))
    from concurrent.futures import ThreadPoolExecutor
    def pk(i):
        d = np.load(CORPUS / "train" / f"{i}.npz"); return np.abs(d["rir_dp"][0, 0]).argmax() / FS * 1e3, np.isfinite(d["rir"]).all() and np.abs(d["rir"]).max() == 1  # noqa: E306
    with ThreadPoolExecutor(16) as p:
        al = list(p.map(pk, g["index"]))
    dist = np.linalg.norm(g["pos_src"][:, 0].astype(float) - g["pos_rcv"][:, 0], axis=1) / 343 * 1e3
    off = np.abs(np.array([x[0] for x in al]) - dist)
    r = dict(n=100, rng=SEED + 1, T20_over_label=q(a), T20_over_label_locked_same_geometries=q(b), direct_lag_ms=dict(max_abs=float(np.abs(lag).max()), n_over_0p25=int((np.abs(lag) > .25).sum())),
             direct_lag_ms_locked=float(np.abs(lagr).max()), all_20000=dict(max_abs_lag_ms_sample_grid=float(off.max()), n_over_0p25=int((off > .25).sum()), all_finite_and_peak_1=bool(all(x[1] for x in al))), files_GB=size / 1e9)
    (REPO / "reports/soundspaces/F/f0_checks.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]
    render(int(sys.argv[2]) if len(sys.argv) > 2 else None) if c == "render" else globals()[c]()
