#!/usr/bin/env python3
"""W1: SoundSpaces with the decay time matched to the HT twins (SoundSpaces venv).

  search   one factor k per room configuration on all six absorption coefficients (clipped at 1), so that the median T20-based RT60 (as in SS1) of 10 RIRs
           (rng 2024) at scattering 0 equals the median of the same 10 HT twins; bisection in log k. -> <DATA>/w1_k.json
  refine   the configurations that miss 5 % over all their RIRs after "render": k from all RIRs of the configuration (secant steps in log k, from the
           search value), then rendered again. Done before any W1 evaluation.
  render   all 685 RIRs at scattering 0 and 0.3 with that k (sets w1_s00, w1_s03); the RT60 check over all RIRs of a configuration (limit 5 %)
           is printed and stored. k is found at scattering 0 (the reading) and kept at 0.3, so that only scattering changes between the two rows.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as R  # noqa: E402
from rirstats import t20  # noqa: E402

DATA, HT, FS = R.DATA, R.HT, R.FS


def direct(r):
    return float(np.sqrt(sum((r["s" + x] - r["m" + x]) ** 2 for x in "xyz")) / 343 * FS)


def alpha(r, k):
    return [min(1.0, k * r[f"alpha{i}"]) for i in range(6)]


def one(a):
    r, k, scat, dif, name = a
    D, I = R.parts(r, scat, dif, alpha=alpha(r, k))
    h = D + R.CAL * I; h = h / np.abs(h).max()
    assert np.isfinite(h).all()
    if name:
        meta = json.loads((HT / r["rel"] / "rotated_metadata.json").read_text()); ref = meta.pop("twin")
        meta["twin"] = dict(variant=f"soundspaces-{name}", source="RLR-Audio-Propagation 4fd446b", scattering=scat, diffraction=bool(dif), indirect_scale=float(R.CAL),
                            indirect_geometry_scale=R.SPEED, absorption_factor=k, absorption=alpha(r, k), measured_from=ref["measured_from"], **R.RAYS)
        d = DATA / name / r["rel"]; (d / "RIR").mkdir(parents=True, exist_ok=True)
        sf.write(str(d / "RIR/twin.wav"), h.astype(np.float32), FS); (d / "rotated_metadata.json").write_text(json.dumps(meta, indent=2))
    return t20(h, direct(r))


def twin(r):
    return t20(sf.read(HT / r["rel"] / "RIR/twin.wav")[0], direct(r))


def main():
    recs, t0 = R.records(), time.time()
    rooms = sorted({r["room"] for r in recs}); G = {q: [r for r in recs if r["room"] == q] for q in rooms}
    with Pool(R.PROCS) as p:
        T = dict(zip([r["rel"] for r in recs], p.map(twin, recs, chunksize=8)))
        rng = np.random.default_rng(2024)
        S = {q: [G[q][i] for i in sorted(rng.choice(len(G[q]), 10, replace=False))] for q in rooms}
        tgt = {q: float(np.median([T[r["rel"]] for r in S[q]])) for q in rooms}
        lo, hi, best = {q: np.log(.05) for q in rooms}, {q: np.log(1.5) for q in rooms}, {}
        for it in range(12):
            todo = [q for q in rooms if q not in best or abs(best[q][1] / tgt[q] - 1) > .01]
            if not todo:
                break
            k = {q: float(np.exp((lo[q] + hi[q]) / 2)) if it else 1.0 for q in todo}
            v = p.map(one, [(r, k[q], 0., 0, None) for q in todo for r in S[q]], chunksize=1)
            for j, q in enumerate(todo):
                m = float(np.median(v[10 * j:10 * j + 10]))
                if q not in best or abs(m / tgt[q] - 1) < abs(best[q][1] / tgt[q] - 1):
                    best[q] = (k[q], m)
                if m < tgt[q]:
                    hi[q] = min(hi[q], np.log(k[q]))  # decays too fast: less absorption
                else:
                    lo[q] = max(lo[q], np.log(k[q]))
            print(f"iteration {it}, {time.time() - t0:.0f} s:", {q[-6:]: (round(best[q][0], 3), round(best[q][1] / tgt[q], 3)) for q in rooms}, flush=True)
        res = {q: dict(k=best[q][0], search_rirs=[r["rel"] for r in S[q]], target_10=tgt[q], ss_10=best[q][1], twin_all=float(np.median([T[r["rel"]] for r in G[q]]))) for q in rooms}
        for name, scat, dif in (("w1_s00", 0., 0), ("w1_s03", .3, 1)):
            v = dict(zip([r["rel"] for r in recs], p.map(one, [(r, best[r["room"]][0], scat, dif, name) for r in recs], chunksize=2)))
            for q in rooms:
                res[q][name] = float(np.median([v[r["rel"]] for r in G[q]]))
            print(name, "done", f"{time.time() - t0:.0f} s", flush=True)
            (DATA / "w1_k.json").write_text(json.dumps(res, indent=1))
    for q in rooms:
        r = res[q]; print(q, f"k {r['k']:.3f} twin {r['twin_all']:.3f} s00 {r['w1_s00']:.3f} ({r['w1_s00'] / r['twin_all'] - 1:+.1%}) s03 {r['w1_s03']:.3f} ({r['w1_s03'] / r['twin_all'] - 1:+.1%})")
    print("ALL DONE")


def refine():
    recs, f = R.records(), DATA / "w1_k.json"; res = json.loads(f.read_text())
    bad = [q for q, v in res.items() if abs(v["w1_s00"] / v["twin_all"] - 1) > .05]; print("refining", bad, flush=True)
    with Pool(R.PROCS) as p:
        for q in bad:
            g, v = [r for r in recs if r["room"] == q], res[q]; v["search"] = dict(k=v["k"], w1_s00=v["w1_s00"], w1_s03=v["w1_s03"])
            med = lambda k, s=0., d=0, n=None: float(np.median(p.map(one, [(r, k, s, d, n) for r in g], chunksize=2)))  # noqa: E731,B023
            k, m, slope = v["k"], v["w1_s00"], -1.0
            for it in range(5):
                k2 = float(k * np.exp(np.log(v["twin_all"] / m) / slope)); m2 = med(k2)
                if abs(np.log(k2 / k)) > 1e-3 and np.log(m2 / m) / np.log(k2 / k) < -.3:
                    slope = float(np.log(m2 / m) / np.log(k2 / k))
                k, m = k2, m2; print(q, it, f"k {k:.3f} {m / v['twin_all'] - 1:+.1%}", flush=True)
                if abs(m / v["twin_all"] - 1) <= .02:
                    break
            v.update(k=k, w1_s00=med(k, n="w1_s00"), w1_s03=med(k, .3, 1, "w1_s03"))
            print(q, "final", f"k {k:.3f} s00 {v['w1_s00'] / v['twin_all'] - 1:+.1%} s03 {v['w1_s03'] / v['twin_all'] - 1:+.1%}", flush=True)
            f.write_text(json.dumps(res, indent=1))
    print("REFINE DONE")


if __name__ == "__main__":
    refine() if sys.argv[1:] == ["refine"] else main()
