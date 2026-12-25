#!/usr/bin/env python3
"""TG (QUEUE 25a): is the trunk gap a floor or a generalization gap? Evaluation only. Plan: EXPERIMENTS_POSITIONS.md, amendment 2026-12-25.

  verify  the shared-clip evaluation below against the stored held-out gap (dclean.gap) of E1 D and the locked model, fold 1
  run     per-clip L_trunk / L_emb / L_KL -> <EXP>/tg/{G1_f<k>,G2}.csv (each file is skipped if it exists)
  report  reports/positions/TG.md, TG/table.csv

Protocol of dclean.gap: 4 clips per pair, SNR 20 dB, seed 42, validation speech, training noise; student on the measured clip against the locked model on the HT twin;
item i = pair i % n of the set sorted by name. Every checkpoint of a set hears the same clips, so zero-shot and trained values are paired:
  G1_f<k>  the fold's E1 training pairs: locked, E1 D, D-clean, K-more, k = 3. The k = 3 checkpoint is reported on its own subset only (and zero-shot on that subset).
  G2       all 1 455 A2-A5 HT pairs: locked and K-more f1-f6; fold k is reported on the pairs without its two held-out loudspeakers, i.e. its G2 training pairs.
Forward passes in fp16 autocast, as in training: on 112 clips x 2 models the means differ from fp32 by < 0.002 % (trunk) and < 0.1 % (emb, kl); verify checks all of fold 1.
All checkpoints: step 5 000, seed 2024. Pooled over folds: clip-weighted means, as the pooled gap of dclean.md.

Reading (fixed in the plan): R = pooled training-pair L_trunk / pooled held-out L_trunk of E1 arm D, six folds. R >= 0.85 "floor"; R <= 0.60 "generalization gap"; else "mixed".
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k as K_  # noqa: E402
import dclean  # noqa: E402
import e1_seeds  # noqa: E402
from e1 import E1, EXP, STEPS, folds, md  # noqa: E402

OUT, REP = EXP / "tg", K_.REP
Q = ("trunk", "emb", "kl")
FLOOR, GEN = .85, .60


def ck(d):
    return d / f"ckpt/step{STEPS}.tar"


def measure(pairs, models, dev="cuda:0", batch=16, clips=4, only=None, amp=True, limit=None):
    """models: name -> checkpoint. One row per clip and model. only: name -> loudspeakers the model is evaluated on (default all). amp: fp16 autocast as in training;
    verify() compares it with the stored fp32 values."""
    import torch
    from common import LOCKED, TRAIN_NOISE, VAL_SPEECH, PairDataset, Taps, collate, features, transform
    from eval_distill import kl, load
    torch.set_num_threads(4)
    pairs = pairs.sort_values("name").reset_index(drop=True)
    tf = transform(); sg = torch.load(EXP / "sigma_HT.pt")
    sd, sc = (sg["sigma_d"] + 1e-6).to(dev), (sg["sigma_c"] + 1e-6).to(dev)
    T = load("L", LOCKED, dev); tt = Taps(T)
    M = {n: (T, tt) if c is None else (lambda m: (m, Taps(m)))(load("L", c, dev)) for n, c in models.items()}
    ds = PairDataset(pairs, VAL_SPEECH, TRAIN_NOISE, snr_range=(20.0, 20.0), seed=42, length=min(len(pairs) * clips, limit or 10 ** 9), fixed_pair=True)
    rows, t0 = [], time.time()
    B = [list(range(i, min(i + batch, len(ds)))) for i in range(0, len(ds), batch)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp), ThreadPoolExecutor(6) as ex:  # threads: /dev/shm is only 64 MB
        get = lambda ks: collate([ds[j] for j in ks])  # noqa: E731
        q, nxt = deque(), iter(B)
        for _ in B[:8]:
            b = next(nxt); q.append((b, ex.submit(get, b)))
        done = 0
        while q:
            ks, f = q.popleft()
            b = next(nxt, None)
            if b is not None:
                q.append((b, ex.submit(get, b)))
            xt, xs, rp, _, _, _ = f.result(); rp = rp.to(dev)
            o = T(features(tf, xt.to(dev)), room_params=rp)
            la, lr, z, H = o[3].clone(), o[4].clone(), tt.z.float().clone(), tt.H.float().clone()
            fx = features(tf, xs.to(dev))
            for n, (m, tp) in M.items():
                w = [i for i, j in enumerate(ks) if only is None or n not in only or pairs.source[j % len(pairs)] in only[n]]
                if not w:
                    continue
                o = m(fx[w], room_params=rp[w])
                v = torch.stack([((tp.H.float() - H[w]).abs() / sc).mean((1, 2, 3)), (((tp.z.float() - z[w]) / sd) ** 2).mean(1), kl(la[w], o[3]) + kl(lr[w], o[4])]).tolist()
                rows += [dict(model=n, item=j, rel=pairs.rel[j % len(pairs)], source=pairs.source[j % len(pairs)], array=pairs.mic[j % len(pairs)][:2], trunk=v[0][a], emb=v[1][a], kl=v[2][a]) for a, j in enumerate(ks[i] for i in w)]
            done += len(ks)
            if done % 400 < batch:
                print(f"{done}/{len(ds)} clips x {len(M)} models, {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows)


def verify():
    f = next(x for x in folds() if x["fold"] == 1)
    x = pd.read_csv(EXP / "pairs_all.csv")
    p = x[x.source.isin(f["heldout"]) & x.twin_path.notna()]
    d = measure(p, {"locked": None, "D": ck(e1_seeds.rd(1, "D", 2024))})
    o = {}
    for n in ("locked", "D"):
        ref = json.loads(dclean.gap_file(n, 1, 2024).read_text())["pooled"]
        o[n] = {q: [float(d[d.model == n][q].mean()), ref[q]] for q in Q}
    d.to_csv(OUT / "verify_clips.csv", index=False)
    dif = max(abs(a / b - 1) for v in o.values() for a, b in v.values())
    OUT.mkdir(exist_ok=True); (OUT / "verify.json").write_text(json.dumps({"values_here_and_stored": o, "max_rel_diff": dif}, indent=1))
    print("verify", o, "max relative difference", dif, flush=True)
    assert dif < .005


def run():
    OUT.mkdir(exist_ok=True)

    def save(d, p):
        d.to_csv(p.with_suffix(".tmp"), index=False, float_format="%.6g"); p.with_suffix(".tmp").rename(p); print("wrote", p, flush=True)
    for k in range(1, 7):
        p = OUT / f"G1_f{k}.csv"
        if not p.exists():
            m = {"locked": None, "D": ck(e1_seeds.rd(k, "D", 2024)), "Dclean": ck(dclean.rd(k, 2024)), "more": ck(K_.rd("more", k, 2024)), "k3": ck(K_.rd("k3", k, 2024))}
            if not K_.res("k3", k, 2024) and not (K_.rd("k3", k, 2024) / "DONE").exists():
                m.pop("k3")
            save(measure(pd.read_csv(E1 / f"f{k}/pairs_train.csv"), m, only={"k3": set(K_.subsets()["folds"][str(k)]["k3"])}), p)
    p = OUT / "G2.csv"
    if not p.exists():
        save(measure(K_.g2(), {"locked": None} | {f"more_f{k}": ck(K_.rd("more", k, 2024)) for k in range(1, 7)}, only={f"more_f{k}": set(f"S{i}" for i in range(9)) - set(K_.subsets()["folds"][str(k)]["heldout"]) for k in range(1, 7)}), p)
    print("TG DONE", flush=True)


def heldout(kind, k):
    if kind in ("more", "k3"):
        r = K_.res(kind, k, 2024)
        return r["gap"]["pooled"] if r and "gap" in r else None
    return json.loads(dclean.gap_file(kind, k, 2024).read_text())["pooled"]


def report():
    rows, S = [], K_.subsets()["folds"]
    have = (OUT / "G2.csv").exists()
    g2 = pd.read_csv(OUT / "G2.csv") if have else pd.DataFrame(columns=["model", "source", "item", "rel"])
    for k in range(1, 7):
        d, h = pd.read_csv(OUT / f"G1_f{k}.csv"), S[str(k)]["heldout"]
        for name, kind, x, model in (("E1 D", "D", d, "D"), ("D-clean", "Dclean", d, "Dclean"), ("K-more (G1)", "more", d, "more"), ("k = 3", "k3", d[d.source.isin(S[str(k)]["k3"])], "k3"),
                                     ("K-more (G2)", "more", g2[~g2.source.isin(h)], f"more_f{k}")):
            t, z, H, H0 = x[x.model == model], x[x.model == "locked"], heldout(kind, k), heldout("locked", k)
            if len(t) == 0 or H is None:
                continue
            z = z[z.item.isin(t.item)]
            assert len(t) == len(z) == 4 * t.rel.nunique() and not t.source.isin(h).any()
            rows.append(dict(ckpt=name, fold=k, n=len(t), n_h=H["n_clips"]) | {f"{q}_tr": t[q].mean() for q in Q} | {f"{q}_zs": z[q].mean() for q in Q} | {f"{q}_ho": H[q] for q in Q} | {f"{q}_zsho": H0[q] for q in Q})
    t = pd.DataFrame(rows)
    P = []
    for n, x in t.groupby("ckpt", sort=False):
        P.append(dict(ckpt=n, fold=f"pooled ({len(x)})", n=x.n.sum(), n_h=x.n_h.sum()) | {f"{q}_{s}": (x[f"{q}_{s}"] * x[w]).sum() / x[w].sum() for q in Q for s, w in (("tr", "n"), ("zs", "n"), ("ho", "n_h"), ("zsho", "n_h"))})
    P = pd.DataFrame(P)
    for x in (t, P):
        x["R"] = x.trunk_tr / x.trunk_ho; x["rem"] = 100 * (1 - x.trunk_tr / x.trunk_zs); x["rem_ho"] = 100 * (1 - x.trunk_ho / x.trunk_zsho)
    a = P[P.ckpt == "E1 D"].iloc[0]
    assert (t.ckpt == "E1 D").sum() == 6
    verdict = "FLOOR" if a.R >= FLOOR else "GENERALIZATION GAP" if a.R <= GEN else "MIXED"
    (REP / "TG").mkdir(exist_ok=True); t.to_csv(REP / "TG/table.csv", index=False, float_format="%.4f")
    ver = json.loads((OUT / "verify.json").read_text())["max_rel_diff"]
    c = [("checkpoint", "ckpt", None), ("fold", "fold", None), ("clips", "n", None), ("L_trunk train", "trunk_tr", ".3f"), ("held-out", "trunk_ho", ".3f"), ("zero-shot, train pairs", "trunk_zs", ".3f"), ("zero-shot, held-out", "trunk_zsho", ".3f"),
         ("R", "R", ".3f"), ("removed, train (%)", "rem", ".1f"), ("removed, held-out (%)", "rem_ho", ".1f")]
    e = [("checkpoint", "ckpt", None), ("fold", "fold", None)] + [(f"{l} {s}", f"{q}_{u}", ".3f") for q, l in (("emb", "L_emb"), ("kl", "L_KL")) for s, u in (("train", "tr"), ("held-out", "ho"), ("zero-shot, train pairs", "zs"), ("zero-shot, held-out", "zsho"))]
    o = ["# TG: training-pair gap check\n", "Plan: `EXPERIMENTS_POSITIONS.md`, amendment 2026-12-25. Evaluation only; reading coded in `scripts/positions/tg.py` before any result.\n",
         f"## Reading: {verdict}\n", f"E1 arm D, six folds pooled: **R = {a.R:.3f}** (training-pair L_trunk {a.trunk_tr:.3f} / held-out {a.trunk_ho:.3f}); limits: floor ≥ {FLOOR:.2f}, generalization gap ≤ {GEN:.2f}. "
         f"Trunk gap removed: {a.rem:.1f} % on the training pairs, {a.rem_ho:.1f} % on the held-out pairs.\n",
         "Descriptive R: " + ", ".join(f"{r.ckpt} {r.R:.3f} ({r.fold.split('(')[1][:-1]} folds)" for r in P.itertuples() if r.ckpt != "E1 D") + ".\n",
         "Checkpoints: step 5 000, seed 2024; the zero-shot is the locked model. Protocol of the held-out cleaning gap: 4 clips per pair, SNR 20 dB, seed 42, validation speech, training noise; student on the measured clip against the locked model "
         f"on the HT twin. Zero-shot and trained values use the same clips. Forward passes in fp16 autocast, as in training (the stored held-out values are fp32). Pooled = clip-weighted. The code reproduces the stored fold-1 held-out gaps of E1 D and the locked model within {100 * ver:.2g} %. "
         + ("R of K-more (G2) divides A2–A5 training pairs by A0/A1 held-out pairs, so it mixes arrays.\n" if have else "**K-more on its G2 training pairs is still to come** (descriptive; it runs after K, to keep K's delay to about an hour).\n"),
         "## Pooled\n", md(P, c), "", md(P, e), "", "## Per fold: trunk\n", md(t, c), "", "## Per fold: embedding and output\n", md(t, e), "", "Per-clip values: `/storage/reie/experiments/id-distill/tg/`. Code: `scripts/positions/tg.py verify run report`.", ""]
    (REP / "TG.md").write_text("\n".join(o)); print("\n".join(o[:12]), md(P, c), sep="\n")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"verify": verify, "run": run, "report": report}[c]()
