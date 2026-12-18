#!/usr/bin/env python3
"""ID-distill stage 6: D-clean (EXPERIMENTS_ID_DISTILL.md, amendments D1-D3).

The student trains only up to ctf_layers[-1] (train_distill.py --arm Dclean: weight_layer, embedding_1dconv, film_conditioner, heads and all
FiLM generators frozen; the decoders train as in D) with the real-clip loss lambda * L_trunk only; L_KL and L_emb are logged, not trained.

  lam        lambda from the E1 arm-D logs (seed 2024, six folds, logged rows of steps 0-500)
  preflight  step-0 L_trunk on 20 training pairs (measured vs twin; twin vs twin), gradient check, 50-step smoke test of fold 1 seed 2024
             -> reports/id-distill/dclean_preflight.md
  queue      18 runs (seed 2024 for all folds, then 2025, then 2026), one per GPU; a GPU starts only after the E2 queue has released it
             ("GPU g: no runs left" in <EXP>/e2/watchdog/chain.log); runs in <EXP>/dclean/f<k>/s<seed>
  gap        held-out cleaning gap (L_trunk, L_emb, L_KL of the model on the measured clip against the locked model on the HT twin, 4 clips per
             held-out pair with an HT pair file, SNR 20 dB, seed 42, validation speech, training noise): zero-shot, D (seeds 2024-2026) and D-clean
  tables     reports/id-distill/dclean_interim.md, dclean/{unit_table_s<seed>.csv, claims.json}
  final      reports/id-distill/dclean.md (claims C1-C3 at the top)

Claims (fixed before any result; seeds 2024-2026, step 5 000, against arm D of the same seeds: E1 for 2024, stage 4b for 2025/2026):
  seed-mean r = mean of a unit's within-mic r over the three seeds; reversal = a (unit, seed) run with r <= -0.5 (36 runs per arm).
  C1 D-clean better than D: D-clean's seed-mean r higher in >= 9 of 12 units and mean (D-clean - D) >= 0.2; "D better" mirrored; else
     "neither better".
  C2 D-clean not worse than D: mean (D-clean - D) seed-mean r >= -0.05 and D-clean's units correct summed over the seeds (of 36) >= D's - 2;
     otherwise "worse".
  C3 D-clean reverses less than D: reversals(D-clean) <= reversals(D) / 2, reversals(D) >= 4, D-clean fewer than D in >= 2 of the 3 seeds;
     reversals(D) < 4: "not testable"; otherwise "not shown".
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
import e1  # noqa: E402
import e1_seeds  # noqa: E402
from e1 import E1, EVERY, EXP, PY, REP, REPO, STEPS, UNITS, evaluate, folds, md  # noqa: E402

sys.path.insert(0, str(REPO / "scripts/distill"))
DC = EXP / "dclean"
SEEDS, REV = (2024, 2025, 2026), -0.5
LAMBDAS = (1, 2, 4, 8)


def rd(k, seed):
    return DC / f"f{k}/s{seed}"


def res(k, seed, step=STEPS):
    p = rd(k, seed) / f"evals/step{step}/results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


# ------------------------------------------------------------------------------------------------------- lambda
def lam():
    rows = []
    for f in folds():
        m = [json.loads(l) for l in (E1 / f"f{f['fold']}/D/log/metrics.jsonl").read_text().splitlines()]
        m = [x for x in m if x["step"] <= 500]
        rows += [dict(fold=f["fold"], step=x["step"], kl=x["real_kl"], emb=x["real_emb"], trunk=x["real_trunk"]) for x in m]
    d = pd.DataFrame(rows)
    ratio = float((d.kl + d.emb + d.trunk).mean() / d.trunk.mean())
    lv = 1 if ratio < 1.41 else min(LAMBDAS, key=lambda v: abs(math.log(v) - math.log(ratio)))
    per = d.groupby("fold").agg(n_rows=("step", "size"), kl=("kl", "mean"), emb=("emb", "mean"), trunk=("trunk", "mean"))
    per["ratio"] = (per.kl + per.emb + per.trunk) / per.trunk
    return lv, ratio, per


# ------------------------------------------------------------------------------------------------------- pre-flight
def preflight():
    import torch
    from common import LOCKED, TRAIN_NOISE, TRAIN_SPEECH, PairDataset, Taps, build_model, collate, features, load_state, transform
    from train_distill import set_trainable
    dev = "cuda:0"
    lv, ratio, per = lam()
    tf = transform()
    sg = torch.load(EXP / "sigma_HT.pt"); sc = (sg["sigma_c"] + 1e-6).to(dev)
    pairs = pd.read_csv(E1 / "f1/pairs_train.csv").sort_values("name").reset_index(drop=True)
    t = build_model(False); load_state(t, LOCKED); t = t.to(dev).eval(); tt = Taps(t)
    s = build_model(False); load_state(s, LOCKED); s = s.to(dev); stp = Taps(s)
    ds = PairDataset(pairs, TRAIN_SPEECH, TRAIN_NOISE, seed=2024, length=20)
    xt, xs, rp, _, _, _ = collate([ds[i] for i in range(20)])
    rp = rp.to(dev)
    out = {}
    with torch.no_grad():
        s.eval()
        t(features(tf, xt.to(dev)), room_params=rp); Ht = tt.H.float()
        s(features(tf, xs.to(dev)), room_params=rp); out["step0_trunk_meas_vs_twin"] = float(((stp.H.float() - Ht).abs() / sc).mean())
        s(features(tf, xt.to(dev)), room_params=rp); out["step0_trunk_twin_vs_twin"] = float(((stp.H.float() - Ht).abs() / sc).mean())
    # gradient check: one real micro-batch, loss = lambda * L_trunk, student in training mode with bn eval as in train_distill
    counts = {}
    for arm in ("D", "Dclean"):
        m = build_model(False); load_state(m, LOCKED)
        tr, fr = set_trainable(m, arm)
        counts[arm] = {"trainable_tensors": len(tr), "frozen_tensors": len(fr), "trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
                       "frozen_params": sum(p.numel() for p in m.parameters() if not p.requires_grad), "frozen": fr}
    newly = sorted(set(counts["Dclean"]["frozen"]) - set(counts["D"]["frozen"]))
    s.train(); s.embedding_1dconv.bn1.eval()
    set_trainable(s, "Dclean")
    s.zero_grad(set_to_none=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False  # as train_distill.py
    from torch.amp import autocast
    with autocast(dtype=torch.float16, device_type="cuda"):  # as in training
        s(features(tf, xs[:2].to(dev)), room_params=rp[:2])
        with torch.no_grad():
            t(features(tf, xt[:2].to(dev)), room_params=rp[:2])
    loss = lv * ((stp.H.float() - tt.H.float()).abs() / sc).mean()
    loss.backward()
    g = {n: (None if p.grad is None else float(p.grad.abs().sum())) for n, p in s.named_parameters()}
    frozen_with_grad = [n for n, p in s.named_parameters() if not p.requires_grad and g[n] not in (None, 0.0)]
    enc = sum(v for n, v in g.items() if n.startswith("encoder.") and v)
    trunk_last = sum(v for n, v in g.items() if n.startswith(f"ctf_layers.{len(s.ctf_layers) - 1}.") and v)
    off = sorted({n.split(".")[0] for n, p in s.named_parameters() if p.requires_grad and not g[n]})
    out.update(gradient_encoder_abs_sum=enc, gradient_last_trunk_abs_sum=trunk_last, frozen_tensors_with_gradient=frozen_with_grad,
               trainable_modules_without_gradient_from_the_real_loss=off)
    assert enc > 0 and not frozen_with_grad and out["step0_trunk_meas_vs_twin"] > 0 and out["step0_trunk_twin_vs_twin"] < 1e-3
    # smoke test (free this process's GPU memory first: the other run shares the GPU)
    del s, t, tt, stp, loss, m
    import gc; gc.collect(); torch.cuda.empty_cache()
    sm = DC / "_preflight_smoke"
    if not (sm / "DONE").exists():
        if sm.exists():
            import shutil; shutil.rmtree(sm)
        f = folds()[0]
        subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", "Dclean", "--lambda-trunk", str(lv), "--pairs", str(E1 / "f1/pairs_train.csv"), "--heldout", *f["heldout"], "--allow-s8", "--steps", "50",
                        "--ckpt-every", "5000", "--sigma", str(EXP / "sigma_HT.pt"), "--seed", "2024", "--out", str(sm), "--device", dev], cwd=REPO, check=True, stdout=open(DC / "_preflight_smoke.log", "w"), stderr=subprocess.STDOUT)
    sl = [json.loads(l) for l in (sm / "log/metrics.jsonl").read_text().splitlines()][-1]
    ri = json.loads((sm / "run_info.json").read_text())
    o = ["# D-clean pre-flight (stage 6)\n", "No result yet. Written and pushed before the first D-clean run.\n",
         f"## λ = {lv}\n", f"From the E1 arm-D logs (seed 2024, all six folds; the logged rows of steps 50–500, each the mean over the 50 optimizer steps before it, so steps 0–500): "
         f"ratio = mean(real_kl + real_emb + real_trunk) / mean(real_trunk), pooled over the folds = **{ratio:.2f}**. On a log scale it is nearest to {lv} in {{1, 2, 4, 8}} "
         f"(|log2 {ratio:.2f} − log2 4| = {abs(math.log2(ratio) - 2):.2f}, |log2 {ratio:.2f} − log2 8| = {abs(math.log2(ratio) - 3):.2f}).\n",
         md(per.reset_index(), [("fold", "fold", None), ("logged rows", "n_rows", None), ("real_kl", "kl", ".3f"), ("real_emb", "emb", ".3f"), ("real_trunk", "trunk", ".3f"), ("ratio", "ratio", ".2f")]), "",
         "## Step 0 (student = locked model), 20 training pairs of fold 1 (seed 2024 draws, SNR U[5, 20] dB, training speech and noise)\n",
         f"- L_trunk, student on the measured clip vs teacher on the HT twin: **{out['step0_trunk_meas_vs_twin']:.4f}** (must be > 0).",
         f"- L_trunk, both on the HT twin: **{out['step0_trunk_twin_vs_twin']:.2e}** (must be ≈ 0).", "",
         "## What trains\n",
         f"- D: {counts['D']['trainable_params']:,} trainable parameters ({counts['D']['trainable_tensors']} tensors), {counts['D']['frozen_params']:,} frozen ({counts['D']['frozen_tensors']} tensors).",
         f"- D-clean: {counts['Dclean']['trainable_params']:,} trainable ({counts['Dclean']['trainable_tensors']} tensors), {counts['Dclean']['frozen_params']:,} frozen ({counts['Dclean']['frozen_tensors']} tensors).",
         f"- Newly frozen in D-clean ({len(newly)} tensors): " + ", ".join(f"`{n}`" for n in newly) + ".",
         "- Reading: `weight_layer` (the attention pooling over frames right after `ctf_layers[-1]`) is on the localization path between the trunk and `angle_fc1`, so it is frozen. "
         "It also feeds `decoder_CTF`; `decoder_CTF`, `decoder_spch` and `decoder_rev` (synthetic reconstruction losses only) train as in D. `film_conditioner` and the `film_embedding_conv*` generators were already frozen in D.",
         "- `train_distill.py` asserts that no tensor downstream of `ctf_layers[-1]` on the localization path, and no FiLM generator, is trainable.", "",
         "## Gradient check (one real micro-batch of 2, loss λ · L_trunk)\n",
         f"- Gradient reaches the encoder: |grad| sum {enc:.3e}; last trunk layer {trunk_last:.3e}.",
         f"- Frozen tensors with a gradient: {len(frozen_with_grad)} (all frozen tensors have no gradient).",
         f"- Trainable modules that get no gradient from the real loss (they train on the synthetic clip only): {', '.join(off)}.", "",
         "## 50-step smoke test (fold 1, seed 2024, λ = %s; micro-batch 2 × 2 accumulation = effective batch 4)\n" % lv,
         f"- Peak memory {sl['mem_gb']:.1f} GB, {sl['sec']:.0f} s for 50 steps including start-up (RTX 6000 Ada, sharing GPU 0 with a running stage 4b run).",
         f"- Step 50: real_trunk {sl['real_trunk']:.3f}, real_total {sl['real_total']:.3f} (= λ · real_trunk), monitored real_emb {sl['real_emb']:.3f}, mon_kl {sl['mon_kl']:.3f}; synthetic total {sl['syn_total']:.3f}; all finite.",
         f"- run_info: trainable {ri['trainable_params']:,} of {ri['total_params']:,} parameters, lambda_trunk {ri['lambda_trunk']}.", "",
         "## Claim rules\n", "Coded in `scripts/id_distill/dclean.py` (`claims`), pushed with this file, before any D-clean result.", ""]
    (REP / "dclean_preflight.md").write_text("\n".join(o))
    print("\n".join(o))
    return lv


def LAM():
    t = (REP / "dclean_preflight.md").read_text()
    return int(t.split("## λ = ")[1].split("\n")[0])


# ------------------------------------------------------------------------------------------------------- cleaning gap
def gap(ckpt, k, dev="cuda:0", clips_per_pair=4, batch=4):
    import torch
    from common import LOCKED, TRAIN_NOISE, VAL_SPEECH, PairDataset, Taps, collate, features, transform
    from eval_distill import kl, load
    f = next(x for x in folds() if x["fold"] == k)
    x = pd.read_csv(EXP / "pairs_all.csv")
    pairs = x[x.source.isin(f["heldout"]) & x.twin_path.notna()].sort_values("name").reset_index(drop=True)
    tf = transform(); sg = torch.load(EXP / "sigma_HT.pt")
    sd, sc = (sg["sigma_d"] + 1e-6).to(dev), (sg["sigma_c"] + 1e-6).to(dev)
    t, s = load("L", LOCKED, dev), load("L", ckpt, dev)
    tt, st = Taps(t), Taps(s)
    ds = PairDataset(pairs, VAL_SPEECH, TRAIN_NOISE, snr_range=(20.0, 20.0), seed=42, length=len(pairs) * clips_per_pair, fixed_pair=True)
    rows = []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            ks = list(range(i, min(i + batch, len(ds))))
            xt, xs, rp, _, _, _ = collate([ds[j] for j in ks]); rp = rp.to(dev)
            ot = t(features(tf, xt.to(dev)), room_params=rp); os_ = s(features(tf, xs.to(dev)), room_params=rp)
            ka, kr = kl(ot[3], os_[3]).tolist(), kl(ot[4], os_[4]).tolist()
            em = (((st.z - tt.z) / sd) ** 2).mean(1).tolist(); tr = ((st.H - tt.H).abs() / sc).mean((1, 2, 3)).tolist()
            for n, j in enumerate(ks):
                rows.append({"array": pairs.array.iloc[j % len(pairs)], "trunk": tr[n], "emb": em[n], "kl": ka[n] + kr[n]})
    d = pd.DataFrame(rows)
    o = {u: {q: float(v[q].mean()) for q in ("trunk", "emb", "kl")} | {"n_clips": len(v)} for u, v in d.groupby("array")}
    o["pooled"] = {q: float(d[q].mean()) for q in ("trunk", "emb", "kl")} | {"n_clips": len(d)}
    o.update(n_pairs=len(pairs), clips_per_pair=clips_per_pair, note="held-out pairs with an HT pair file (T6 pairs have none)")
    return o


def gap_file(kind, k, seed=None):
    return DC / "gap" / (f"locked_f{k}.json" if kind == "locked" else f"{kind}_f{k}_s{seed}.json")


def gaps_for(k, seed, dev="cuda:0"):
    """Gap of D-clean, D (same fold and seed) and zero-shot, each computed once."""
    from common import LOCKED
    (DC / "gap").mkdir(parents=True, exist_ok=True)
    jobs = [("Dclean", rd(k, seed) / f"ckpt/step{STEPS}.tar", gap_file("Dclean", k, seed)), ("D", e1_seeds.rd(k, "D", seed) / f"ckpt/step{STEPS}.tar", gap_file("D", k, seed)),
            ("locked", LOCKED, gap_file("locked", k))]
    for kind, ck, p in jobs:
        if not p.exists() and Path(ck).exists():
            p.write_text(json.dumps(gap(ck, k, dev) | {"ckpt": str(ck)}, indent=1))


def G(kind, k, seed=None):
    p = gap_file(kind, k, seed)
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------------------------------------------- tables, claims
def table_dc(seed, step=STEPS):
    """e1.unit_table with arm D's columns read from the D-clean runs of this seed (columns renamed C_*)."""
    orig = e1.res
    e1.res = lambda k, arm, s: e1_seeds.E1_RES(k, "locked", 0) if arm == "locked" else (res(k, seed, s) if arm == "D" else None)
    try:
        t = e1.unit_table(step)
    finally:
        e1.res = orig
    return t.rename(columns={c: "C_" + c[2:] for c in t.columns if c.startswith("D_")}).drop(columns=[c for c in t.columns if c.startswith("L_")], errors="ignore")


def claims(TD, TC):
    """TD, TC: {seed: unit table} of D and D-clean (D-clean columns C_*). Only judged when all 36 runs of both are in."""
    if not all(f"D_r" in TD[s] and TD[s].D_r.notna().all() and "C_r" in TC[s] and TC[s].C_r.notna().all() for s in SEEDS):
        return {"complete": False}
    mD, mC = sum(TD[s].D_r for s in SEEDS) / 3, sum(TC[s].C_r for s in SEEDS) / 3
    d = mC - mD
    hi, lo = int((d > 0).sum()), int((d < 0).sum())
    c1 = "D-CLEAN BETTER" if hi >= 9 and d.mean() >= .2 else "D BETTER" if lo >= 9 and -d.mean() >= .2 else "NEITHER BETTER"
    cD, cC = sum(int(TD[s].D_correct.astype(bool).sum()) for s in SEEDS), sum(int(TC[s].C_correct.astype(bool).sum()) for s in SEEDS)
    c2 = "NOT WORSE" if d.mean() >= -.05 and cC >= cD - 2 else "WORSE"
    rD, rC = {s: int((TD[s].D_r <= REV).sum()) for s in SEEDS}, {s: int((TC[s].C_r <= REV).sum()) for s in SEEDS}
    tD, tC = sum(rD.values()), sum(rC.values())
    c3 = "NOT TESTABLE" if tD < 4 else "D-CLEAN REVERSES LESS" if tC <= tD / 2 and sum(rC[s] < rD[s] for s in SEEDS) >= 2 else "NOT SHOWN"
    return {"complete": True, "C1": {"verdict": c1, "units_Dclean_higher": hi, "units_D_higher": lo, "mean_difference": float(d.mean()), "seed_mean_r_Dclean": [round(float(v), 4) for v in mC], "seed_mean_r_D": [round(float(v), 4) for v in mD]},
            "C2": {"verdict": c2, "mean_difference": float(d.mean()), "units_correct_Dclean": cC, "units_correct_D": cD},
            "C3": {"verdict": c3, "reversals_Dclean": {str(s): rC[s] for s in SEEDS}, "reversals_D": {str(s): rD[s] for s in SEEDS}, "total_Dclean": tC, "total_D": tD}}


def tables(final=False):
    TD = {s: e1_seeds.table(s) for s in SEEDS}
    TC = {s: table_dc(s) for s in SEEDS}
    TC0 = {s: table_dc(s, EVERY) for s in SEEDS}
    (REP / "dclean").mkdir(exist_ok=True)
    for s in SEEDS:
        TC[s].to_csv(REP / f"dclean/unit_table_s{s}.csv", index=False, float_format="%.4f")
    C = claims(TD, TC)
    (REP / "dclean/claims.json").write_text(json.dumps(C, indent=1))
    n = {s: int(TC[s].C_r.notna().sum()) if "C_r" in TC[s] else 0 for s in SEEDS}
    # per seed: framework criteria (descriptive) and reversals, D-clean next to D
    S = []
    for s in SEEDS:
        for who, t in (("D-clean", TC[s].rename(columns={c: "D_" + c[2:] for c in TC[s].columns if c.startswith("C_")})), ("D", TD[s])):
            if "D_r" not in t or t.D_r.isna().any():
                continue
            V = e1.verdicts(t.assign(L_r=float("nan")))["D"]
            row = {"seed": s, "arm": who, "framework": V["framework"], "reversals": int((t.D_r <= REV).sum())}
            row.update({k: c["value"] + (" ✓" if c["met"] else " ✗") for k, c in V["criteria"].items()})
            S.append(row)
    S = pd.DataFrame(S)
    crit = list(e1.verdicts(TD[2024].assign(L_r=float("nan")))["D"]["criteria"])
    sc = [("seed", "seed", None), ("arm", "arm", None), ("framework", "framework", None), ("units correct", crit[0], None), ("mean r", crit[1], None), ("below constant", crit[2], None),
          ("fidelity", crit[3], None), ("guard", crit[4], None), ("reversals (r ≤ −0.5)", "reversals", None)]
    U = TD[2024][["unit", "heldout", "twin_r"]].copy()
    for s in SEEDS:
        U[f"D_r{s}"] = TD[s].D_r if "D_r" in TD[s] else float("nan")
        U[f"C_r{s}"] = TC[s].C_r if "C_r" in TC[s] else float("nan")
    U["D_mean"], U["C_mean"] = U[[f"D_r{s}" for s in SEEDS]].mean(1, skipna=False), U[[f"C_r{s}" for s in SEEDS]].mean(1, skipna=False)
    U["diff"] = U.C_mean - U.D_mean
    uc = [("unit", "unit", None), ("held out", "heldout", None), ("twin r", "twin_r", "+.2f")] + [(f"D r {s}", f"D_r{s}", "+.2f") for s in SEEDS] + [(f"D-clean r {s}", f"C_r{s}", "+.2f") for s in SEEDS] + \
         [("D seed-mean", "D_mean", "+.2f"), ("D-clean seed-mean", "C_mean", "+.2f"), ("D-clean − D", "diff", "+.2f")]
    # cleaning gap per run (pooled over the fold's held-out pairs)
    Gr = []
    for f in folds():
        k = f["fold"]; z = G("locked", k)
        for s in SEEDS:
            for kind in ("D", "Dclean"):
                g = G(kind, k, s)
                if g:
                    Gr.append(dict(fold=k, seed=s, arm="D-clean" if kind == "Dclean" else "D", **{q: g["pooled"][q] for q in ("trunk", "emb", "kl")}, **{f"zs_{q}": z["pooled"][q] for q in ("trunk", "emb", "kl")} if z else {}))
    Gr = pd.DataFrame(Gr)
    gc = [("fold", "fold", None), ("seed", "seed", None), ("arm", "arm", None), ("L_trunk", "trunk", ".3f"), ("L_emb", "emb", ".3f"), ("L_KL", "kl", ".3f"), ("zero-shot L_trunk", "zs_trunk", ".3f"),
          ("zero-shot L_emb", "zs_emb", ".3f"), ("zero-shot L_KL", "zs_kl", ".3f")]
    cols = [("unit", "unit", None), ("RIRs", "n_rirs", None)] + [(f"D-clean {n_}", f"C_{k}", f) for n_, k, f in (("correct", "correct", None), ("r", "r", "+.2f"), ("raw", "raw", ".1f"), ("fidelity", "fidelity", None),
                                                                                                   ("below constant", "below_const", None), ("memo raw", "memo_raw", ".1f"), ("guard", "synth", ".2f"))]
    o = ["" if final else "# D-clean (stage 6): interim\n",
         f"Regenerated by `scripts/id_distill/dclean.py tables` after every run. λ = {LAM()}. D-clean runs done at step 5 000: " + ", ".join(f"s{s} {n[s]}/6 folds" if False else f"s{s} {n[s]}/12 units" for s in SEEDS) + ".\n",
         "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, evaluation seed 42; judged step 5 000. D = arm D of the same seed (2024: E1; 2025, 2026: stage 4b). r = within-microphone r.\n",
         "## Per seed (E1 framework criteria, descriptive)\n", md(S, sc) if len(S) else "(none yet)", "",
         "## Per unit: within-mic r, D and D-clean\n", md(U, uc), ""]
    for s in SEEDS:
        if "C_r" in TC[s] and TC[s].C_r.notna().any():
            o += [f"## D-clean, seed {s}, step 5 000\n", md(TC[s], cols), "", f"Step 2 500 (monitoring only): r " + " ".join(f"{x:+.2f}" for x in TC0[s].C_r) + "\n"]
    o += ["## Held-out cleaning gap (pooled over the fold's held-out pairs, 4 clips per pair)\n",
          "Model on the measured clip against the locked model on the HT twin; the held-out pairs that have an HT pair file (T6 pairs have none); SNR 20 dB, seed 42, validation speech, training noise; checkpoints at step 5 000.\n",
          md(Gr, gc) if len(Gr) else "(none yet)", "", "## Claims\n", "```json", json.dumps(C, indent=1), "```", ""]
    body = "\n".join(o)
    (REP / "dclean_interim.md").write_text(body)
    return TD, TC, C, U, S, Gr, body


def final():
    TD, TC, C, U, S, Gr, body = tables(final=True)
    assert C["complete"], "not all 36 D-clean and D runs are in"
    c1, c2, c3 = C["C1"], C["C2"], C["C3"]
    P = []
    zs = lambda k, key: e1_seeds.E1_RES(k, "locked", 0)[key]["pooled"]  # noqa: E731

    def pool(rows):
        n = sum(x["n_clips"] for x in rows)
        return {q: sum(x[q] * x["n_clips"] for x in rows) / n for q in ("raw_mae_deg", "edge_fraction")}

    def gp(kind):
        g = [G(kind, f["fold"], s) for f in folds() for s in SEEDS] if kind != "locked" else [G("locked", f["fold"]) for f in folds()]
        n = sum(x["pooled"]["n_clips"] for x in g)
        return {q: sum(x["pooled"][q] * x["pooled"]["n_clips"] for x in g) / n for q in ("trunk", "emb", "kl")}
    for name, get, gk in [("locked model, zero-shot", lambda k: zs(k, "heldout"), "locked"), ("locked model on the HT twins (ceiling)", lambda k: zs(k, "teacher_twin"), None)]:
        p = pool([get(f["fold"]) for f in folds()])
        P.append(dict(what=name, raw=p["raw_mae_deg"], edge=p["edge_fraction"], **({f"g_{q}": v for q, v in gp(gk).items()} if gk else {})))
    c = [e1_seeds.E1_RES(f["fold"], "locked", 0)["trainsrc_const"]["pooled"] for f in folds()]
    P.append(dict(what="training-source constant", raw=sum(x["raw_mae_deg"] * x["n_rirs"] for x in c) / sum(x["n_rirs"] for x in c)))
    for who, arm, getr, T, col in (("D-clean", "Dclean", lambda k, s: res(k, s), TC, "C"), ("D", "D", lambda k, s: e1_seeds.res(k, "D", STEPS, s), TD, "D"), ("L", "L", lambda k, s: e1_seeds.res(k, "L", STEPS, s), None, "L")):
        rs = [getr(f["fold"], s) for f in folds() for s in SEEDS]
        p = pool([r["heldout"]["pooled"] for r in rs])
        memo = sum(r["train_memo"]["pooled"]["raw_mae_deg"] for r in rs) / len(rs)
        T = T or {s: e1_seeds.table(s) for s in SEEDS}
        rr = pd.concat([T[s][f"{col}_r"] for s in SEEDS])
        row = dict(what=f"{who}, seeds 2024-2026", raw=p["raw_mae_deg"], edge=p["edge_fraction"], r=float(rr.mean()), correct=f"{int(sum(T[s][f'{col}_correct'].astype(bool).sum() for s in SEEDS))}/36",
                   rev=f"{int((rr <= REV).sum())}/36", memo=memo)
        if arm != "L":
            row.update({f"g_{q}": v for q, v in gp(arm).items()})
        P.append(row)
    P = pd.DataFrame(P)
    pc = [("", "what", None), ("raw (°)", "raw", ".1f"), ("edge", "edge", ".3f"), ("mean r", "r", "+.3f"), ("units correct", "correct", None), ("reversals", "rev", None), ("memo raw (°)", "memo", ".1f"),
          ("gap L_trunk", "g_trunk", ".3f"), ("gap L_emb", "g_emb", ".3f"), ("gap L_KL", "g_kl", ".3f")]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    top = ["# D-clean (stage 6): distillation as a cleaning front end\n",
           f"Plan: `EXPERIMENTS_ID_DISTILL.md` stage 6 (amendments D1–D3). λ = {LAM()} (`dclean_preflight.md`). Claims judged at step 5 000 on seeds 2024–2026 against arm D of the same seeds, with the rules coded in `scripts/id_distill/dclean.py` before any result.\n",
           "## Claims\n",
           f"- **C1 (D-clean better than D): {c1['verdict']}.** D-clean's seed-mean r higher in {c1['units_Dclean_higher']} of 12 units, D's in {c1['units_D_higher']}; mean (D-clean − D) {c1['mean_difference']:+.3f} (needed: ≥ 9 units and ≥ +0.2).",
           f"- **C2 (D-clean not worse than D): {c2['verdict']}.** Mean (D-clean − D) {c2['mean_difference']:+.3f} (needed ≥ −0.05); units correct over the three seeds D-clean {c2['units_correct_Dclean']}/36, D {c2['units_correct_D']}/36 (needed ≥ D − 2).",
           f"- **C3 (D-clean reverses less than D): {c3['verdict']}.** Reversals (r ≤ −0.5) of 36 runs: D-clean {c3['total_Dclean']} ({', '.join(f's{k} {v}' for k, v in c3['reversals_Dclean'].items())}), D {c3['total_D']} ({', '.join(f's{k} {v}' for k, v in c3['reversals_D'].items())}); "
           "needed: D ≥ 4, D-clean ≤ D / 2, fewer in ≥ 2 of 3 seeds.", "",
           "## Pooled over the three seeds (descriptive)\n", "Clip-level means over all held-out RIRs of the six folds and three seeds; r over 36 unit-runs; memo = raw error on the training pairs (5 clips), mean over runs; gap = held-out cleaning gap (see below), clip-weighted.\n",
           md(P, pc), ""]
    tail = ["## Runs, commands, commit\n", "- W&B project `rec-rir-localization`, group `id-distill`: " + ", ".join(f"dclean-f{f['fold']}-s{s}" for s in SEEDS for f in folds()) + ".",
            f"- Training: `train_distill.py --arm Dclean --lambda-trunk {LAM()} --pairs <EXP>/e1/f<k>/pairs_train.csv --heldout Sa Sb --allow-s8 --steps 5000 --ckpt-every 2500 --sigma <EXP>/sigma_HT.pt --seed <seed>`; queue `scripts/id_distill/dclean.py queue`. "
            "Runs: `/storage/reie/experiments/id-distill/dclean/f<k>/s<seed>/`.", f"- Report generated at commit {commit} (`dclean.py final`).", ""]
    (REP / "dclean.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail))
    print("\n".join(top))


# ------------------------------------------------------------------------------------------------------- queue
def report(k, seed):
    from eval_distill import git_push, status_line
    d = rd(k, seed)
    for s in (EVERY, STEPS):
        r = evaluate(k, "Dclean", d / f"ckpt/step{s}.tar", d / f"evals/step{s}")
    gaps_for(k, seed)
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    TD, TC, *_ = tables()
    h, g, gd, z = r["heldout"], G("Dclean", k, seed), G("D", k, seed), G("locked", k)
    dr = TD[seed].set_index("unit")
    status_line(f"D-clean f{k} seed {seed} (held out {'+'.join(r['heldout_sources'])}, lambda {LAM()}) step {STEPS}: " + "; ".join(
        f"{u} {'correct' if h[u]['unit_correct'] else 'NOT correct'}, r {h[u]['within_mic_r']:+.2f} (D same seed {dr.loc[f'f{k}-{u}', 'D_r']:+.2f}), raw {h[u]['raw_mae_deg']:.1f}" for u in UNITS)
        + f"; held-out gap L_trunk/L_emb/L_KL {g['pooled']['trunk']:.3f}/{g['pooled']['emb']:.3f}/{g['pooled']['kl']:.3f} (D {gd['pooled']['trunk']:.3f}/{gd['pooled']['emb']:.3f}/{gd['pooled']['kl']:.3f}, zero-shot "
        f"{z['pooled']['trunk']:.3f}/{z['pooled']['emb']:.3f}/{z['pooled']['kl']:.3f}); memo raw {r['train_memo']['pooled']['raw_mae_deg']:.1f}; synthetic guard {r['synth_1000']['angle_mae_deg']:.2f}.")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "dclean_interim.md", REP / "dclean"], f"id-distill D-clean: f{k} s{seed} evaluated")
    print("evaluated and reported", flush=True)


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    lv = LAM()
    gpus, info, mutex = os.environ.get("E1_GPUS", "0 1").split(), {f["fold"]: f for f in folds()}, threading.Lock()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    todo, tries = [(f["fold"], s) for s in SEEDS for f in folds()], {}
    e2log = EXP / "e2/watchdog/chain.log"

    def train(k, seed, env, gpu):
        d = rd(k, seed)
        if d.exists():
            o = d.parent / "_interrupted"; o.mkdir(exist_ok=True); d.rename(o / f"{d.name}-{int(time.time())}")
        d.mkdir(parents=True)
        n = len(list((d.parent / "_interrupted").glob(f"{d.name}-*"))) if (d.parent / "_interrupted").exists() else 0
        f = info[k]
        (d / "fold_info.json").write_text(json.dumps({"id_distill": "D-clean (stage 6)", "fold": k, "seed": seed, "lambda_trunk": lv, "heldout_sources": f["heldout"], "train_sources": f["train"],
                                                      "filtered_train_pairs": f["kept_by_source_array"], "clamped_metadata": "height >= 2.5 m, RT60 >= 0.2 s", "teacher_input": "HT twin", "judged_step": STEPS,
                                                      "wandb_group": "id-distill", "attempt": n + 1}, indent=1))
        name = f"dclean-f{k}-s{seed}"
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--id", name + (f"-r{n + 1}" if n else ""), "--group", "id-distill", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow",
                                 "--tags", "id-distill", "dclean", f"fold-{k}", f"seed-{seed}", "--notes", f"D-clean fold {k}, seed {seed}, lambda {lv}. Plan: reports/id-distill/EXPERIMENTS_ID_DISTILL.md stage 6"],
                                cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        log(f"f{k} s{seed}: training on GPU {gpu}")
        with open(d / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", "Dclean", "--lambda-trunk", str(lv), "--pairs", str(E1 / f"f{k}/pairs_train.csv"), "--heldout", *f["heldout"], "--allow-s8", "--steps", str(STEPS),
                                "--ckpt-every", str(EVERY), "--sigma", str(EXP / "sigma_HT.pt"), "--seed", str(seed), "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"],
                               cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (d / "DONE").exists():
            return True
        sync.terminate(); log(f"f{k} s{seed}: training stopped, exit {c}")
        with mutex:
            again = tries.get((k, seed), 0) == 0; tries[k, seed] = 1
            if again:
                todo.append((k, seed))
        status_line(f"D-clean f{k} s{seed}: training BLOCKED (exit {c}, see {d}/train.log); " + ("rerun at the end." if again else "second failure, left."))
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"id-distill D-clean: f{k} s{seed} blocked")
        return False

    def worker(gpu):
        while not (e2log.exists() and f"GPU {gpu}: no runs left" in e2log.read_text()):
            time.sleep(120)
        log(f"GPU {gpu} released by E2")
        env, ev = env_for(gpu), None
        while True:
            with mutex:
                if not todo:
                    break
                k, seed = todo.pop(0)
            d = rd(k, seed)
            if not (d / "DONE").exists() and not train(k, seed, env, gpu):
                continue
            if all(res(k, seed, s) for s in (EVERY, STEPS)) and G("Dclean", k, seed):
                continue
            if ev:
                ev.wait()
            ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/id_distill'); import dclean; dclean.report({k}, {seed})"], cwd=REPO, env=env, stdout=open(d / "eval.log", "a"), stderr=subprocess.STDOUT)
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
        {"preflight": preflight, "queue": queue, "tables": lambda: tables(), "final": final}[c]()
