#!/usr/bin/env python3
"""ID-distill stage 8: D-diff (EXPERIMENTS_ID_DISTILL.md, amendments E1, E2). Training: scripts/id_distill/train_ddiff.py.

  sigma      <EXP>/sigma_diff_HT.pt: per-dimension std of the teacher's embedding difference over 2 000 pairs of pairs drawn from the kept
             training pairs of all folds (seed 7, SNR U[5, 20] dB, training speech and noise)
  preflight  500-step run of fold 1, seed 2024, lambda = 0 (L_diff logged, not trained) -> lambda; step-0 checks on 50 pairs of pairs;
             frozen tensors unchanged; pairs-of-pairs statistics per fold -> reports/id-distill/ddiff_preflight.md
  queue      18 runs (seed 2024 for all folds, then 2025, then 2026), one per GPU; runs in <EXP>/ddiff/f<k>/s<seed>
  tables     reports/id-distill/ddiff_interim.md, ddiff/{unit_table_s<seed>.csv, claims.json}
  final      reports/id-distill/ddiff.md (claims E-A to E-D at the top)

Held-out gaps (checkpoint at step 5 000, D of the same fold and seed, and the locked model; computed once each):
  cleaning gap     dclean.gap: L_trunk, L_emb, L_KL against the locked model on the HT twins (held-out pairs with an HT pair file)
  difference gap   L_diff on all pairs of the two held-out sources at the same configuration and microphone (both with an HT pair file),
                   4 clips per pair of pairs, SNR 20 dB, seed 42, validation speech, training noise

Claims (fixed before any result; judged step 5 000; against arm D of the same seed: E1 for 2024, stage 4b for 2025/2026):
  E-A cleaner embedding: pooled held-out L_emb (cleaning gap, clip-weighted over the six folds) <= 0.8 x D's, in each seed.
  E-B better ordering: seed-mean r higher than D's in >= 9 of 12 units and mean over units of the difference >= +0.2; else "not shown".
  E-C lower angle error: pooled clip-level raw angle error (six folds) at least 3 deg below D's, in each seed.
  E-D not worse than D: mean seed-mean r difference >= -0.05, units correct summed over the seeds >= D's - 2, and the raw angle error
      pooled over the three seeds <= D's + 2 deg; otherwise "worse".
Pooled raw angle error = clip-level mean over all held-out clips of the six folds (each fold's pooled value weighted by its clips).
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dclean  # noqa: E402
import e1  # noqa: E402
import e1_seeds  # noqa: E402
from e1 import E1, EVERY, EXP, PY, REP, REPO, STEPS, UNITS, evaluate, folds, md  # noqa: E402

sys.path.insert(0, str(REPO / "scripts/distill"))
DD = EXP / "ddiff"
SEEDS, REV, LAMBDAS = (2024, 2025, 2026), -0.5, (0.5, 1, 2, 4, 8)
SIGD = EXP / "sigma_diff_HT.pt"


def rd(k, seed):
    return DD / f"f{k}/s{seed}"


def res(k, seed, step=STEPS):
    p = rd(k, seed) / f"evals/step{step}/results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


def kept():
    x = pd.read_csv(EXP / "pairs_all.csv")
    return x[x.kept].sort_values("name").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------- sigma, pre-flight
def sigma():
    import torch
    from train_ddiff import sigma_diff
    sd, st, n = sigma_diff(kept())
    torch.save({"sigma_delta": sd, "n_pairs_of_pairs": n, "seed": 7, "pairs": "kept HT pairs of all folds", **{"stats": st}}, SIGD)
    print(n, st, float(sd.min()), float(sd.median()), float(sd.max()))


def LAM():
    t = (REP / "ddiff_preflight.md").read_text()
    return float(t.split("## λ = ")[1].split("\n")[0])


def preflight():
    import torch
    from common import LOCKED, TRAIN_NOISE, TRAIN_SPEECH, Taps, build_model, features, load_state, transform
    from torch.amp import autocast
    from train_ddiff import PairOfPairs
    dev = "cuda:0"
    f1 = folds()[0]
    pf = DD / "_preflight"
    if not (pf / "DONE").exists():
        if pf.exists():
            import shutil; shutil.rmtree(pf)
        subprocess.run([PY, "scripts/id_distill/train_ddiff.py", "--pairs", str(E1 / "f1/pairs_train.csv"), "--heldout", *f1["heldout"], "--steps", "500", "--ckpt-every", "500",
                        "--sigma", str(EXP / "sigma_HT.pt"), "--sigma-diff", str(SIGD), "--lambda-diff", "0", "--seed", "2024", "--out", str(pf), "--device", dev],
                       cwd=REPO, check=True, stdout=open(DD / "_preflight.log", "w"), stderr=subprocess.STDOUT)
    m = pd.DataFrame([json.loads(l) for l in (pf / "log/metrics.jsonl").read_text().splitlines()])
    m = m[m.step <= 500]
    ratio = float(m.real_emb.mean() / m.real_diff.mean())
    lv = min(LAMBDAS, key=lambda v: abs(math.log(v) - math.log(ratio)))
    # step-0 checks on 50 pairs of pairs (fold 1 training pairs, seed 2024 draws)
    tf = transform(); sD = (torch.load(SIGD)["sigma_delta"] + 1e-6).to(dev)
    t = build_model(False); load_state(t, LOCKED); t = t.to(dev).eval(); tt = Taps(t)
    ds = PairOfPairs(pd.read_csv(E1 / "f1/pairs_train.csv").sort_values("name").reset_index(drop=True), TRAIN_SPEECH, TRAIN_NOISE, seed=2024)
    tw, me = [], []
    with torch.no_grad():
        for k in range(50):
            xt, xs, rp, *_ = ds[k]; rp = rp.to(dev)
            with autocast(dtype=torch.float16, device_type="cuda"):
                t(features(tf, xt.to(dev)), room_params=rp); zt = tt.z.float()
                t(features(tf, xs.to(dev)), room_params=rp); zs = tt.z.float()
            dt = zt[0] - zt[1]
            tw.append(float(((((zt[0] - zt[1]) - dt) / sD) ** 2).mean())); me.append(float((((zs[0] - zs[1] - dt) / sD) ** 2).mean()))
    # frozen tensors unchanged after 500 steps
    from train_distill import set_trainable
    ref = build_model(False); load_state(ref, LOCKED); _, frozen = set_trainable(ref, "D")
    ck = torch.load(pf / "ckpt/step500.tar", map_location="cpu", weights_only=False)["model"]
    rs = ref.state_dict()
    changed_frozen = [n for n in frozen if not torch.equal(ck[n].cpu(), rs[n].cpu())]
    changed_trainable = sum(not torch.equal(ck[n].cpu(), rs[n].cpu()) for n, p in ref.named_parameters() if p.requires_grad)
    assert not changed_frozen and max(tw) < 1e-6 and min(me) > 0
    sg = torch.load(SIGD)
    # pairs-of-pairs statistics per fold
    st = []
    for f in folds():
        s = PairOfPairs(pd.read_csv(E1 / f"f{f['fold']}/pairs_train.csv").sort_values("name").reset_index(drop=True), TRAIN_SPEECH, TRAIN_NOISE).stats()
        st.append(dict(fold=f["fold"], held=" + ".join(f["heldout"]), rec=s["recordings"], nop=s["without_partner"], pos=s["positions_with_pairs"], cmin=s["source_combinations_per_position"]["min"],
                       cmed=s["source_combinations_per_position"]["median"], cmax=s["source_combinations_per_position"]["max"]))
    st = pd.DataFrame(st)
    ri = json.loads((pf / "run_info.json").read_text())
    last = m.iloc[-1]
    o = ["# D-diff pre-flight (stage 8)\n", "No D-diff result yet. Written and pushed, with the claim rules in `scripts/id_distill/ddiff.py`, before the first D-diff run.\n",
         f"## λ = {lv:g}\n",
         f"500-step run of fold 1, seed 2024, with the D-diff sampler and λ = 0 (L_diff logged, not trained): ratio = mean(real_emb) / mean(real_diff) over the logged rows of steps 0–500 "
         f"(each the mean over the 50 steps before it) = {m.real_emb.mean():.4f} / {m.real_diff.mean():.4f} = **{ratio:.3f}**; nearest in {{0.5, 1, 2, 4, 8}} on a log scale: **{lv:g}**.\n",
         "## σ_Δ (`sigma_diff_HT.pt`)\n",
         f"Locked model on the HT twins of {sg['n_pairs_of_pairs']} pairs of pairs drawn from the kept training pairs of all folds (seed 7, SNR U[5, 20] dB, training speech and noise). "
         f"Per-dimension std of Δt over the 96 dimensions: min {float(sg['sigma_delta'].min()):.3f}, median {float(sg['sigma_delta'].median()):.3f}, max {float(sg['sigma_delta'].max()):.3f} "
         f"(σ for L_emb, `sigma_HT.pt`: median {float(torch.load(EXP / 'sigma_HT.pt')['sigma_d'].median()):.3f}).\n",
         "## Step-0 checks (student = locked model; 50 pairs of pairs of fold 1, seed 2024 draws, SNR U[5, 20] dB)\n",
         f"- L_diff with the student on the twins: max {max(tw):.2e} (must be ≈ 0).",
         f"- L_diff with the student on the measured clips: mean {np.mean(me):.3f}, min {min(me):.3f}, max {max(me):.3f} (must be > 0).",
         f"- After the 500 steps: {len(changed_frozen)} of {len(frozen)} frozen tensors changed (none may); {changed_trainable} trainable tensors changed.", "",
         "## Pairs of pairs per fold\n",
         "A = a training recording with at least one partner (same configuration, array and microphone, other source), drawn uniformly; B = one of its partners, drawn uniformly. "
         "Recordings without a partner are never drawn as A (they can't be drawn as B either, having no partner). Source combinations are counted per configuration × microphone.\n",
         md(st, [("fold", "fold", None), ("held out", "held", None), ("training recordings", "rec", None), ("without partner", "nop", None), ("positions with pairs", "pos", None),
                 ("source combinations per position: min", "cmin", None), ("median", "cmed", ".1f"), ("max", "cmax", None)]), "",
         "## Batches and weights\n",
         "Micro-batches alternate: real (A and B, the student on the measured clips, the teacher on their HT twins) and synthetic (two clips of the locked corpus with the original losses). "
         "With 2-step accumulation each optimizer step sees 2 real and 2 synthetic clips. D sums one synthetic and one real clip per micro-batch and divides by the accumulation, so a step's "
         "gradient is mean(synthetic) + mean(real) over its clips. D-diff takes each micro-batch's loss as the mean over its two clips and does not divide by the accumulation, which gives the same "
         "mean(synthetic) + mean(real), plus λ · L_diff once per pair of pairs. Gradient clipping, fp16, AdamW, schedule, frozen parts and σ are D's (`train_distill.py` functions reused).\n",
         f"Pre-flight run: {ri['trainable_params']:,} trainable of {ri['total_params']:,} parameters (as D); at step 500 real_emb {last.real_emb:.3f}, real_diff {last.real_diff:.3f}, real_kl {last.real_kl:.3f}, "
         f"synthetic {last.syn_total:.3f}; peak memory {last.mem_gb:.1f} GB; {last.sec / 5:.0f} s per 100 steps (sharing nothing; both GPUs otherwise idle).\n",
         "## Claim rules\n", "E-A to E-D as written in the plan, coded in `ddiff.claims`.", ""]
    (REP / "ddiff_preflight.md").write_text("\n".join(o)); print("\n".join(o))


# ------------------------------------------------------------------------------------------------------- gaps
def diffgap(ckpt, k, dev="cuda:0", clips=4):
    import torch
    from common import LOCKED, TRAIN_NOISE, VAL_SPEECH, Taps, features, transform
    from eval_distill import load
    from train_ddiff import PairOfPairs
    f = next(x for x in folds() if x["fold"] == k)
    x = pd.read_csv(EXP / "pairs_all.csv")
    p = x[x.source.isin(f["heldout"]) & x.twin_path.notna()].sort_values("name").reset_index(drop=True)
    a, b = sorted(f["heldout"])
    fixed = [(int(i), int(j)) for (_, g) in p.groupby(["room", "mic"]) if set(g.source) == {a, b} for i in g.index[g.source == a] for j in g.index[g.source == b]]
    ds = PairOfPairs(p, VAL_SPEECH, TRAIN_NOISE, snr_range=(20.0, 20.0), seed=42, fixed=fixed)
    tf = transform(); sD = (torch.load(SIGD)["sigma_delta"] + 1e-6).to(dev)
    t, s = load("L", LOCKED, dev), load("L", ckpt, dev); tt, st = Taps(t), Taps(s)
    rows = []
    with torch.no_grad():
        for kk in range(len(fixed) * clips):
            xt, xs, rp, _, _, (i, j) = ds[kk]; rp = rp.to(dev)
            t(features(tf, xt.to(dev)), room_params=rp); s(features(tf, xs.to(dev)), room_params=rp)
            zt, zs = tt.z.float(), st.z.float()
            rows.append({"array": p.array[i], "diff": float(((((zs[0] - zs[1]) - (zt[0] - zt[1])) / sD) ** 2).mean())})
    d = pd.DataFrame(rows)
    o = {u: {"diff": float(v["diff"].mean()), "n_clips": len(v)} for u, v in d.groupby("array")}
    o["pooled"] = {"diff": float(d["diff"].mean()), "n_clips": len(d)}
    o.update(n_pairs_of_pairs=len(fixed), clips_per_pair=clips)
    return o


def gap_file(kind, what, k, seed=None):
    return DD / "gap" / (f"{what}_locked_f{k}.json" if kind == "locked" else f"{what}_{kind}_f{k}_s{seed}.json")


def G(kind, what, k, seed=None):
    p = gap_file(kind, what, k, seed)
    return json.loads(p.read_text()) if p.exists() else None


def gaps_for(k, seed, dev="cuda:0"):
    from common import LOCKED
    (DD / "gap").mkdir(parents=True, exist_ok=True)
    for kind, ck in (("Ddiff", rd(k, seed) / f"ckpt/step{STEPS}.tar"), ("D", e1_seeds.rd(k, "D", seed) / f"ckpt/step{STEPS}.tar"), ("locked", LOCKED)):
        for what, fn in (("clean", dclean.gap), ("diff", diffgap)):
            p = gap_file(kind, what, k, seed)
            if not p.exists() and Path(ck).exists():
                if what == "clean" and kind in ("D", "locked"):  # already computed in stage 6
                    q = dclean.gap_file(kind, k, seed)
                    if q.exists():
                        p.write_text(q.read_text()); continue
                p.write_text(json.dumps(fn(ck, k, dev) | {"ckpt": str(ck)}, indent=1))


# ------------------------------------------------------------------------------------------------------- tables, claims
def table_dd(seed, step=STEPS):
    orig = e1.res
    e1.res = lambda k, arm, s: e1_seeds.E1_RES(k, "locked", 0) if arm == "locked" else (res(k, seed, s) if arm == "D" else None)
    try:
        t = e1.unit_table(step)
    finally:
        e1.res = orig
    return t.rename(columns={c: "X_" + c[2:] for c in t.columns if c.startswith("D_")}).drop(columns=[c for c in t.columns if c.startswith("L_")], errors="ignore")


def pooled_heldout(get):
    rows = [get(f["fold"]) for f in folds()]
    if any(r is None for r in rows):
        return None
    n = sum(r["heldout"]["pooled"]["n_clips"] for r in rows)
    return {q: sum(r["heldout"]["pooled"][q] * r["heldout"]["pooled"]["n_clips"] for r in rows) / n for q in ("raw_mae_deg", "fold_mae_deg", "dist_mae_m", "edge_fraction")} | {"n_clips": n}


def pooled_gap(kind, what, seed=None):
    g = [G(kind, what, f["fold"], seed) for f in folds()]
    if any(x is None for x in g):
        return None
    n = sum(x["pooled"]["n_clips"] for x in g)
    keys = ("trunk", "emb", "kl") if what == "clean" else ("diff",)
    return {q: sum(x["pooled"][q] * x["pooled"]["n_clips"] for x in g) / n for q in keys}


def claims(TD, TX):
    done = all("D_r" in TD[s] and TD[s].D_r.notna().all() and "X_r" in TX[s] and TX[s].X_r.notna().all() for s in SEEDS)
    gX, gD = {s: pooled_gap("Ddiff", "clean", s) for s in SEEDS}, {s: pooled_gap("D", "clean", s) for s in SEEDS}
    if not done or any(v is None for v in (*gX.values(), *gD.values())):
        return {"complete": False}
    rX = {s: pooled_heldout(lambda k: res(k, s)) for s in SEEDS}
    rD = {s: pooled_heldout(lambda k: e1_seeds.res(k, "D", STEPS, s)) for s in SEEDS}
    mX, mD = sum(TX[s].X_r for s in SEEDS) / 3, sum(TD[s].D_r for s in SEEDS) / 3
    d = mX - mD
    hi = int((d > 0).sum())
    ea = all(gX[s]["emb"] <= .8 * gD[s]["emb"] for s in SEEDS)
    eb = hi >= 9 and d.mean() >= .2
    ec = all(rX[s]["raw_mae_deg"] <= rD[s]["raw_mae_deg"] - 3 for s in SEEDS)
    cX, cD = sum(int(TX[s].X_correct.astype(bool).sum()) for s in SEEDS), sum(int(TD[s].D_correct.astype(bool).sum()) for s in SEEDS)
    allX = sum(rX[s]["raw_mae_deg"] * rX[s]["n_clips"] for s in SEEDS) / sum(rX[s]["n_clips"] for s in SEEDS)
    allD = sum(rD[s]["raw_mae_deg"] * rD[s]["n_clips"] for s in SEEDS) / sum(rD[s]["n_clips"] for s in SEEDS)
    ed = d.mean() >= -.05 and cX >= cD - 2 and allX <= allD + 2
    return {"complete": True,
            "E-A": {"verdict": "CLEANER EMBEDDING" if ea else "NOT SHOWN", "L_emb_Ddiff": {str(s): gX[s]["emb"] for s in SEEDS}, "L_emb_D": {str(s): gD[s]["emb"] for s in SEEDS},
                    "ratio": {str(s): gX[s]["emb"] / gD[s]["emb"] for s in SEEDS}},
            "E-B": {"verdict": "BETTER ORDERING" if eb else "NOT SHOWN", "units_Ddiff_higher": hi, "units_D_higher": int((d < 0).sum()), "mean_difference": float(d.mean()),
                    "seed_mean_r_Ddiff": [round(float(v), 4) for v in mX], "seed_mean_r_D": [round(float(v), 4) for v in mD]},
            "E-C": {"verdict": "LOWER ANGLE ERROR" if ec else "NOT SHOWN", "raw_Ddiff": {str(s): rX[s]["raw_mae_deg"] for s in SEEDS}, "raw_D": {str(s): rD[s]["raw_mae_deg"] for s in SEEDS}},
            "E-D": {"verdict": "NOT WORSE" if ed else "WORSE", "mean_r_difference": float(d.mean()), "units_correct_Ddiff": cX, "units_correct_D": cD, "raw_all_seeds_Ddiff": allX, "raw_all_seeds_D": allD}}


def tables(final=False):
    TD = {s: e1_seeds.table(s) for s in SEEDS}
    TX = {s: table_dd(s) for s in SEEDS}
    TX0 = {s: table_dd(s, EVERY) for s in SEEDS}
    (REP / "ddiff").mkdir(exist_ok=True)
    for s in SEEDS:
        TX[s].to_csv(REP / f"ddiff/unit_table_s{s}.csv", index=False, float_format="%.4f")
    C = claims(TD, TX)
    (REP / "ddiff/claims.json").write_text(json.dumps(C, indent=1))
    n = {s: int(TX[s].X_r.notna().sum()) if "X_r" in TX[s] else 0 for s in SEEDS}
    S = []
    for s in SEEDS:
        for who, t, get in (("D-diff", TX[s].rename(columns={c: "D_" + c[2:] for c in TX[s].columns if c.startswith("X_")}), lambda k: res(k, s)), ("D", TD[s], lambda k: e1_seeds.res(k, "D", STEPS, s))):
            if "D_r" not in t or t.D_r.isna().any():
                continue
            p = pooled_heldout(get)
            memo = np.mean([get(f["fold"])["train_memo"]["pooled"]["raw_mae_deg"] for f in folds()])
            gd = [get(f["fold"])["synth_1000"]["angle_mae_deg"] for f in folds()]
            S.append({"seed": s, "arm": who, "raw": p["raw_mae_deg"], "fold": p["fold_mae_deg"], "dist": p["dist_mae_m"], "edge": p["edge_fraction"], "r": float(t.D_r.mean()),
                      "correct": f"{int(t.D_correct.astype(bool).sum())}/12", "rev": int((t.D_r <= REV).sum()), "memo": memo, "guard": f"{min(gd):.2f}-{max(gd):.2f}"})
    S = pd.DataFrame(S)
    sc = [("seed", "seed", None), ("arm", "arm", None), ("raw (°)", "raw", ".1f"), ("folded (°)", "fold", ".1f"), ("distance (m)", "dist", ".2f"), ("edge", "edge", ".3f"), ("mean r", "r", "+.3f"),
          ("units correct", "correct", None), ("reversals", "rev", None), ("memo raw (°)", "memo", ".1f"), ("guard (°)", "guard", None)]
    U = TD[2024][["unit", "heldout", "twin_r"]].copy()
    for s in SEEDS:
        U[f"D_r{s}"] = TD[s].D_r
        U[f"X_r{s}"] = TX[s].X_r if "X_r" in TX[s] else float("nan")
    U["D_mean"], U["X_mean"] = U[[f"D_r{s}" for s in SEEDS]].mean(1, skipna=False), U[[f"X_r{s}" for s in SEEDS]].mean(1, skipna=False)
    U["diff"] = U.X_mean - U.D_mean
    uc = [("unit", "unit", None), ("held out", "heldout", None), ("twin r", "twin_r", "+.2f")] + [(f"D r {s}", f"D_r{s}", "+.2f") for s in SEEDS] + [(f"D-diff r {s}", f"X_r{s}", "+.2f") for s in SEEDS] + \
         [("D seed-mean", "D_mean", "+.2f"), ("D-diff seed-mean", "X_mean", "+.2f"), ("D-diff − D", "diff", "+.2f")]
    Gr = []
    for f in folds():
        k = f["fold"]
        for s in SEEDS:
            for kind, nm in (("D", "D"), ("Ddiff", "D-diff")):
                c, dfx = G(kind, "clean", k, s), G(kind, "diff", k, s)
                if c and dfx:
                    Gr.append(dict(fold=k, seed=s, arm=nm, trunk=c["pooled"]["trunk"], emb=c["pooled"]["emb"], kl=c["pooled"]["kl"], diff=dfx["pooled"]["diff"]))
        c, dfx = G("locked", "clean", k), G("locked", "diff", k)
        if c and dfx:
            Gr.append(dict(fold=k, seed="–", arm="zero-shot", trunk=c["pooled"]["trunk"], emb=c["pooled"]["emb"], kl=c["pooled"]["kl"], diff=dfx["pooled"]["diff"]))
    Gr = pd.DataFrame(Gr)
    gc = [("fold", "fold", None), ("seed", "seed", None), ("arm", "arm", None), ("L_trunk", "trunk", ".3f"), ("L_emb", "emb", ".3f"), ("L_KL", "kl", ".3f"), ("L_diff", "diff", ".3f")]
    cols = [("unit", "unit", None), ("RIRs", "n_rirs", None)] + [(f"D-diff {n_}", f"X_{k}", f) for n_, k, f in (("correct", "correct", None), ("r", "r", "+.2f"), ("raw", "raw", ".1f"), ("fidelity", "fidelity", None),
                                                                                                  ("below constant", "below_const", None), ("memo raw", "memo_raw", ".1f"), ("guard", "synth", ".2f"))]
    o = ["" if final else "# D-diff (stage 8): interim\n",
         f"Regenerated by `scripts/id_distill/ddiff.py tables` after every run. λ = {LAM():g}. D-diff units done at step 5 000: " + ", ".join(f"s{s} {n[s]}/12" for s in SEEDS) + ".\n",
         "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, evaluation seed 42; judged step 5 000. D = arm D of the same seed (2024: E1; 2025, 2026: stage 4b). "
         "Raw etc. are clip-level means pooled over the six folds' held-out RIRs. r = within-microphone r.\n",
         "## Per seed\n", md(S, sc) if len(S) else "(none yet)", "",
         "## Per unit: within-mic r, D and D-diff\n", md(U, uc), ""]
    for s in SEEDS:
        if "X_r" in TX[s] and TX[s].X_r.notna().any():
            o += [f"## D-diff, seed {s}, step 5 000\n", md(TX[s], cols), "", "Step 2 500 (monitoring only): r " + " ".join(f"{x:+.2f}" for x in TX0[s].X_r) + "\n"]
    o += ["## Held-out cleaning gap and difference gap (per fold, pooled over its held-out pairs)\n",
          "Cleaning gap: the model on the measured clip against the locked model on the HT twin (held-out pairs with an HT pair file, 4 clips each). Difference gap: L_diff on all pairs of the two held-out sources "
          "at the same configuration and microphone (4 clips each). SNR 20 dB, seed 42, validation speech, training noise; checkpoints at step 5 000.\n",
          md(Gr, gc) if len(Gr) else "(none yet)", "", "## Claims\n", "```json", json.dumps(C, indent=1), "```", ""]
    body = "\n".join(o)
    (REP / "ddiff_interim.md").write_text(body)
    return TD, TX, C, U, S, Gr, body


def final():
    TD, TX, C, U, S, Gr, body = tables(final=True)
    assert C["complete"], "not all 36 D-diff and D runs and gaps are in"
    a, b, c, d = C["E-A"], C["E-B"], C["E-C"], C["E-D"]
    P = []
    for nm, kind, seed in (("zero-shot", "locked", None), *(("D, seed %d" % s, "D", s) for s in SEEDS), *(("D-diff, seed %d" % s, "Ddiff", s) for s in SEEDS)):
        cg, dg = pooled_gap(kind, "clean", seed), pooled_gap(kind, "diff", seed)
        P.append(dict(what=nm, trunk=cg["trunk"], emb=cg["emb"], kl=cg["kl"], diff=dg["diff"]))
    P = pd.DataFrame(P)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    fs = lambda x: ", ".join(f"s{k} {v:.1f}" for k, v in x.items())  # noqa: E731
    top = ["# D-diff (stage 8): matching embedding differences\n",
           f"Plan: `EXPERIMENTS_ID_DISTILL.md` stage 8 (amendments E1, E2). λ = {LAM():g} (`ddiff_preflight.md`). Claims judged at step 5 000 against arm D of the same seeds, with the rules coded in `scripts/id_distill/ddiff.py` before any result.\n",
           "## Claims\n",
           f"- **E-A (cleaner embedding): {a['verdict']}.** Pooled held-out L_emb D-diff / D: " + ", ".join(f"s{s} {a['L_emb_Ddiff'][s]:.3f} / {a['L_emb_D'][s]:.3f} (× {a['ratio'][s]:.2f})" for s in a["ratio"]) + " (needed ≤ 0.8 in each seed).",
           f"- **E-B (better ordering): {b['verdict']}.** D-diff's seed-mean r higher in {b['units_Ddiff_higher']} of 12 units, D's in {b['units_D_higher']}; mean difference {b['mean_difference']:+.3f} (needed ≥ 9 units and ≥ +0.2).",
           f"- **E-C (lower angle error): {c['verdict']}.** Pooled raw angle error D-diff: {fs(c['raw_Ddiff'])}°; D: {fs(c['raw_D'])}° (needed ≥ 3° lower in each seed).",
           f"- **E-D (not worse than D): {d['verdict']}.** Mean r difference {d['mean_r_difference']:+.3f} (needed ≥ −0.05); units correct {d['units_correct_Ddiff']}/36 vs D {d['units_correct_D']}/36 (needed ≥ D − 2); "
           f"raw over the three seeds {d['raw_all_seeds_Ddiff']:.1f}° vs D {d['raw_all_seeds_D']:.1f}° (needed ≤ D + 2°).", "",
           "## Held-out gaps, pooled over the six folds (clip-weighted)\n", md(P, [("", "what", None), ("L_trunk", "trunk", ".3f"), ("L_emb", "emb", ".3f"), ("L_KL", "kl", ".3f"), ("L_diff", "diff", ".3f")]), ""]
    tail = ["## Runs, commands, commit\n", "- W&B project `rec-rir-localization`, group `id-distill`: " + ", ".join(f"ddiff-f{f['fold']}-s{s}" for s in SEEDS for f in folds()) + ".",
            f"- Training: `scripts/id_distill/train_ddiff.py --pairs <EXP>/e1/f<k>/pairs_train.csv --heldout Sa Sb --steps 5000 --ckpt-every 2500 --sigma <EXP>/sigma_HT.pt --sigma-diff <EXP>/sigma_diff_HT.pt "
            f"--lambda-diff {LAM():g} --seed <seed>`; queue `scripts/id_distill/ddiff.py queue`. Runs: `/storage/reie/experiments/id-distill/ddiff/f<k>/s<seed>/`.", f"- Report generated at commit {commit} (`ddiff.py final`).", ""]
    (REP / "ddiff.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail))
    print("\n".join(top))


# ------------------------------------------------------------------------------------------------------- queue
def report(k, seed):
    from eval_distill import git_push, status_line
    d = rd(k, seed)
    for s in (EVERY, STEPS):
        r = evaluate(k, "Ddiff", d / f"ckpt/step{s}.tar", d / f"evals/step{s}")
    gaps_for(k, seed)
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    TD, *_ = tables()
    h, dr = r["heldout"], TD[seed].set_index("unit")
    g, gd, z = G("Ddiff", "clean", k, seed), G("D", "clean", k, seed), G("locked", "clean", k)
    f_, fd, fz = G("Ddiff", "diff", k, seed), G("D", "diff", k, seed), G("locked", "diff", k)
    status_line(f"D-diff f{k} seed {seed} (held out {'+'.join(r['heldout_sources'])}, lambda {LAM():g}) step {STEPS}: " + "; ".join(
        f"{u} {'correct' if h[u]['unit_correct'] else 'NOT correct'}, r {h[u]['within_mic_r']:+.2f} (D same seed {dr.loc[f'f{k}-{u}', 'D_r']:+.2f}), raw {h[u]['raw_mae_deg']:.1f}" for u in UNITS)
        + f"; held-out L_emb {g['pooled']['emb']:.3f} (D {gd['pooled']['emb']:.3f}, zero-shot {z['pooled']['emb']:.3f}), L_diff {f_['pooled']['diff']:.3f} (D {fd['pooled']['diff']:.3f}, zero-shot {fz['pooled']['diff']:.3f}); "
        f"memo raw {r['train_memo']['pooled']['raw_mae_deg']:.1f}; synthetic guard {r['synth_1000']['angle_mae_deg']:.2f}.")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "ddiff_interim.md", REP / "ddiff"], f"id-distill D-diff: f{k} s{seed} evaluated")
    print("evaluated and reported", flush=True)


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    lv = LAM()
    gpus, info, mutex = os.environ.get("E1_GPUS", "0 1").split(), {f["fold"]: f for f in folds()}, threading.Lock()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    todo, tries = [(f["fold"], s) for s in SEEDS for f in folds()], {}

    def train(k, seed, env, gpu):
        d = rd(k, seed)
        if d.exists():
            o = d.parent / "_interrupted"; o.mkdir(exist_ok=True); d.rename(o / f"{d.name}-{int(time.time())}")
        d.mkdir(parents=True)
        n = len(list((d.parent / "_interrupted").glob(f"{d.name}-*"))) if (d.parent / "_interrupted").exists() else 0
        f = info[k]
        (d / "fold_info.json").write_text(json.dumps({"id_distill": "D-diff (stage 8)", "fold": k, "seed": seed, "lambda_diff": lv, "heldout_sources": f["heldout"], "train_sources": f["train"],
                                                      "filtered_train_pairs": f["kept_by_source_array"], "clamped_metadata": "height >= 2.5 m, RT60 >= 0.2 s", "teacher_input": "HT twin", "judged_step": STEPS,
                                                      "wandb_group": "id-distill", "attempt": n + 1}, indent=1))
        name = f"ddiff-f{k}-s{seed}"
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--id", name + (f"-r{n + 1}" if n else ""), "--group", "id-distill", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow",
                                 "--tags", "id-distill", "ddiff", f"fold-{k}", f"seed-{seed}", "--notes", f"D-diff fold {k}, seed {seed}, lambda {lv:g}. Plan: reports/id-distill/EXPERIMENTS_ID_DISTILL.md stage 8"],
                                cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        log(f"f{k} s{seed}: training on GPU {gpu}")
        with open(d / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/id_distill/train_ddiff.py", "--pairs", str(E1 / f"f{k}/pairs_train.csv"), "--heldout", *f["heldout"], "--steps", str(STEPS), "--ckpt-every", str(EVERY),
                                "--sigma", str(EXP / "sigma_HT.pt"), "--sigma-diff", str(SIGD), "--lambda-diff", str(lv), "--seed", str(seed), "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"],
                               cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (d / "DONE").exists():
            return True
        sync.terminate(); log(f"f{k} s{seed}: training stopped, exit {c}")
        with mutex:
            again = tries.get((k, seed), 0) == 0; tries[k, seed] = 1
            if again:
                todo.append((k, seed))
        status_line(f"D-diff f{k} s{seed}: training BLOCKED (exit {c}, see {d}/train.log); " + ("rerun at the end." if again else "second failure, left."))
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"id-distill D-diff: f{k} s{seed} blocked")
        return False

    def worker(gpu):
        env, ev = env_for(gpu), None
        while True:
            with mutex:
                if not todo:
                    break
                k, seed = todo.pop(0)
            d = rd(k, seed)
            if not (d / "DONE").exists() and not train(k, seed, env, gpu):
                continue
            if all(res(k, seed, s) for s in (EVERY, STEPS)) and G("Ddiff", "diff", k, seed):
                continue
            if ev:
                ev.wait()
            ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/id_distill'); import ddiff; ddiff.report({k}, {seed})"], cwd=REPO, env=env, stdout=open(d / "eval.log", "a"), stderr=subprocess.STDOUT)
            log(f"f{k} s{seed}: trained, evaluation started on GPU {gpu}")
        if ev:
            ev.wait()
        log(f"GPU {gpu}: no runs left")

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [(f["fold"], s) for s in SEEDS for f in folds() if not res(f["fold"], s)]
    log(f"chain done; runs without a final evaluation: {left}")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"sigma": sigma, "preflight": preflight, "queue": queue, "tables": lambda: tables(), "final": final}[c]()
