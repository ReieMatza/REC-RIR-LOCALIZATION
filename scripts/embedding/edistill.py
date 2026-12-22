#!/usr/bin/env python3
"""Embedding distillation (reports/embedding/EXPERIMENTS_EMBEDDING_DISTILL.md): E1 arm D with the headroom composites C-4c and C-3.

  g0      build the composites (composite.py), reproduction check (live synthetic test and dEchorate measured protocol against the
          headroom numbers), zero-shot on the measured RIRs and the ceiling on the HT twins (all 685, then per fold), sigma for L_emb per
          composite, 50-step smoke tests -> reports/embedding/G0.md
  queue   36 runs: seed 2024 folds 1-6, then 2025, then 2026; C-4c on GPU 0 and C-3 on GPU 1 for the same fold and seed
  tables  reports/embedding/G1_interim.md, reports/embedding/G1/{runs.csv, readings.json}
  final   reports/embedding/distill.md (G-A and G-B at the top)

Runs: /storage/reie/experiments/embedding/distill/<C4c|C3>/f<k>/s<seed>; training = train_distill.py --arm D --composite <ckpt>, everything else
as E1 arm D (fold pairs, sigma_HT for L_trunk, steps, schedule, replay, frozen parts mapped by composite.set_trainable).
Evaluation = e1.evaluate (held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, seed 42; array swap; memorisation; synthetic
guard = first 1 000 standard test clips) with composite checkpoints loaded through composite.patch(), plus the held-out cleaning gap against
the composite's own teacher on the HT twins.

Readings (fixed in the plan, coded before any G1 result):
  G-A C-4c distils better than C-3: mean within-mic r (12 units) of C-4c minus C-3, averaged over the three seeds, >= +0.10 and positive in
      >= 2 of 3 seeds; units correct of C-4c summed over the seeds >= C-3's; reversals (r <= -0.5) of C-4c summed <= C-3's. Else "not shown".
  G-B guard: every run's synthetic guard <= its composite's own standard-protocol test error + 2 deg (C-4c 16.904, C-3 18.567); runs outside
      are listed and their numbers marked invalid.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "scripts/id_distill"), str(REPO / "scripts/distill"), str(REPO)]
import composite  # noqa: E402

composite.patch()
import e1  # noqa: E402
import e1_seeds  # noqa: E402
from e1 import E1, EVERY, EXP, PY, STEPS, UNITS, folds, md  # noqa: E402

D = Path("/storage/reie/experiments/embedding/distill")
REP = REPO / "reports/embedding"
VARS, SEEDS, REV = ("4c", "3"), (2024, 2025, 2026), -0.5
HEAD = Path("/storage/reie/experiments/embedding/H1")
TREES = {"meas": EXP / "stage1c/meas_clamped", "twin": EXP / "stage1b/twins/HT"}


def hr(v):
    return json.loads((HEAD / f"{v}_s2024/results.json").read_text())


def guard_limit(v):
    return hr(v)["test"]["angle_mae_deg"] + 2


def sig_path(v):
    return D / f"sigma_{composite.NAMES[v]}.pt"


def rd(v, k, s):
    return D / composite.NAMES[v] / f"f{k}/s{s}"


def res(v, k, s, step=STEPS):
    p = rd(v, k, s) / f"evals/step{step}/results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


# ------------------------------------------------------------------------------------------------------- G0
def sigma(v, dev="cuda:0", n=2000, batch=8):
    """As stage3.sigma (2 000 clips, seed 7, SNR U[5, 20], training speech and noise, HT twins of the kept pairs), sigma of z for the composite;
    sigma for L_trunk is the existing one (sigma_HT.pt)."""
    from torch.amp import autocast
    from common import TRAIN_NOISE, TRAIN_SPEECH, PairDataset, Taps, collate, features, transform
    if sig_path(v).exists():
        return torch.load(sig_path(v))
    x = pd.read_csv(EXP / "pairs_all.csv"); x = x[x.kept].sort_values("name").reset_index(drop=True)
    tf, m = transform(), composite.load(composite.ckpt_path(v), dev).eval(); taps = Taps(m)
    ds = PairDataset(x, TRAIN_SPEECH, TRAIN_NOISE, seed=7)
    zs = zq = nz = 0
    with torch.no_grad():
        for i in range(0, n, batch):
            xt, xs, rp, a, r, k = collate([ds[j] for j in range(i, min(i + batch, n))])
            with autocast(dtype=torch.float16, device_type="cuda"):
                m(features(tf, xt.to(dev)), room_params=rp.to(dev))
            z = taps.z.double(); zs, zq, nz = zs + z.sum(0), zq + (z * z).sum(0), nz + z.shape[0]
    sd = ((zq / nz - (zs / nz) ** 2).clamp_min(0)).sqrt().float().cpu()
    old = torch.load(EXP / "sigma_HT.pt")
    out = {"sigma_d": sd, "sigma_c": old["sigma_c"], "n_clips": int(nz), "seed": 7, "n_pairs": len(x), "sigma_c_from": str(EXP / "sigma_HT.pt"), "composite": v}
    torch.save(out, sig_path(v))
    return out


def g0_one(v, dev="cuda:0"):
    """Composite v: build, live checks, zero-shot/ceiling evaluations, sigma. Writes D/g0_<name>.json."""
    from big_eval import dech
    from eval_distill import synth
    from scripts.twin_adapt.eval_ckpt import load_preds
    p = composite.save_initial(v)
    o = {"ckpt": str(p)}
    h = hr(v)
    s = synth("L", p, dev, 5000)
    o["synthetic"] = {"live": s, "headroom": h["test"], "pass": abs(s["angle_mae_deg"] - h["test"]["angle_mae_deg"]) <= .1 and abs(s["distance_mae_m"] - h["test"]["distance_mae_m"]) <= .002}
    for kind, tree in TREES.items():
        csv = dech(p, tree, D / f"zeroshot_{composite.NAMES[v]}/{kind}", "normal", dev)
        df = load_preds(csv)
        raw = float((df.pred_angle_deg - df.gt_angle_deg).abs().mean())
        o[kind] = {"raw_live": raw, "raw_headroom": h[f"dech_{kind}"]["pooled"]["raw_mae_deg"], "n_clips": len(df), "csv": str(csv)}
        o[kind]["pass"] = abs(raw - o[kind]["raw_headroom"]) <= .1
    sg = sigma(v, dev)
    o["sigma_d"] = {"min": float(sg["sigma_d"].min()), "median": float(sg["sigma_d"].median()), "max": float(sg["sigma_d"].max()), "n_clips": sg["n_clips"]}
    tr, fr = composite.set_trainable(composite.load(p))
    c = composite.load(p)
    pn = dict(c.named_parameters())
    o["trainable"] = {"n_params": sum(pn[n].numel() for n in tr), "n_tensors": len(tr), "names": tr}
    o["frozen"] = {"n_params": sum(pn[n].numel() for n in fr), "n_tensors": len(fr), "names": fr}
    (D / f"g0_{composite.NAMES[v]}.json").write_text(json.dumps(o, indent=1, default=float))
    print(v, {k: o[k]["pass"] for k in ("synthetic", "meas")}, flush=True)
    return o


def smoke(v, dev="cuda:0"):
    out = D / f"smoke_{composite.NAMES[v]}"
    if not (out / "DONE").exists():
        f = folds()[0]
        subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", "D", "--composite", str(composite.ckpt_path(v)), "--pairs", str(E1 / "f1/pairs_train.csv"), "--heldout", *f["heldout"],
                        "--allow-s8", "--steps", "50", "--ckpt-every", "5000", "--sigma", str(sig_path(v)), "--seed", "2024", "--out", str(out), "--device", dev], cwd=REPO, check=True,
                       stdout=open(D / f"smoke_{composite.NAMES[v]}.log", "w"), stderr=subprocess.STDOUT)
    m = [json.loads(l) for l in (out / "log/metrics.jsonl").read_text().splitlines()][-1]
    return {"mem_gb": m["mem_gb"], "sec_50_steps": m["sec"], "real_kl": m.get("real_kl"), "real_emb": m.get("real_emb"), "real_trunk": m.get("real_trunk"), "syn_total": m.get("syn_total")}


def g0_md():
    G = {v: json.loads((D / f"g0_{composite.NAMES[v]}.json").read_text()) for v in VARS}
    S = {v: json.loads((D / f"smoke_{composite.NAMES[v]}.json").read_text()) for v in VARS if (D / f"smoke_{composite.NAMES[v]}.json").exists()}
    ok = all(G[v]["synthetic"]["pass"] and G[v]["meas"]["pass"] for v in VARS)
    o = ["# Embedding distillation, G0: the composites\n", f"Check: **{'PASS' if ok else 'FAIL'}**.\n",
         "Composite = locked backbone up to x_CTF (weight_layer pooling) + the headroom head (seed 2024) on x_CTF and the 7 metadata entries; the locked decoder_CTF stays attached. "
         "Code: `scripts/embedding/composite.py`. Checkpoints: `/storage/reie/experiments/embedding/distill/composites/`.\n",
         "## Reproduction check (live forward passes, no training)\n", "| composite | synthetic test angle, live / headroom | distance, live / headroom | dEchorate measured raw, live / headroom | HT twin raw, live / headroom | pass |", "|---|---|---|---|---|---|"]
    for v in VARS:
        g = G[v]
        o.append(f"| C-{v} | {g['synthetic']['live']['angle_mae_deg']:.3f} / {g['synthetic']['headroom']['angle_mae_deg']:.3f} | {g['synthetic']['live']['distance_mae_m']:.4f} / {g['synthetic']['headroom']['distance_mae_m']:.4f} | "
                 f"{g['meas']['raw_live']:.2f} / {g['meas']['raw_headroom']:.2f} | {g['twin']['raw_live']:.2f} / {g['twin']['raw_headroom']:.2f} | {'yes' if g['synthetic']['pass'] and g['meas']['pass'] else 'NO'} |")
    o += ["", "Synthetic: the 5 000 standard-protocol clips (cached input features of the 19.557° reference), class-level metric. dEchorate: 685 ID RIRs × 20 clips, clamped metadata, SNR 20 dB, seed 42 (E1 protocol, eval_but). "
          "Tolerance 0.1° and 0.002 m.\n", "## σ for L_emb (per composite) and L_trunk\n"]
    for v in VARS:
        s = G[v]["sigma_d"]
        o.append(f"- C-{v}: σ of z over {s['n_clips']} HT-twin clips of the kept training pairs (seed 7, SNR U[5, 20] dB, training speech and noise; as `stage3.py sigma`): median {s['median']:.3f} (min {s['min']:.3f}, max {s['max']:.3f}). "
                 f"σ for L_trunk: the existing `sigma_HT.pt` (the backbone is the locked one). File: `{sig_path(v)}`.")
    o += ["", "## Trainable and frozen parameters (E1 arm D mapped to the composite)\n",
          "Trained: the backbone as in E1 arm D (everything but its FiLM generators) and the composite's embedding stage (`net.emb`, in the role of `embedding_1dconv`). Frozen: the composite's heads (`net.angle_fc1-3`, `net.radius_head`, "
          "`net.film_angle_1/2`, `net.film_radius`), `net.film_conditioner`, every FiLM generator (backbone and embedding stage: `net.emb.films` in 4c, `net.emb.e.film_post_conv1/2` in 3), and the locked embedding stage and heads "
          "of the backbone, which the composite does not use. BatchNorm in eval mode (`net.emb.e.bn1` in C-3). Dropout in the frozen heads and the 4c transformer's dropout are active in training, as the locked heads' dropout in E1.\n"]
    for v in VARS:
        g = G[v]
        o.append(f"- C-{v}: trainable {g['trainable']['n_params']:,} parameters in {g['trainable']['n_tensors']} tensors; frozen {g['frozen']['n_params']:,} in {g['frozen']['n_tensors']} tensors.")
        o.append(f"  - trainable outside the backbone: " + ", ".join(f"`{n}`" for n in g["trainable"]["names"] if not n.startswith("bb.")))
        o.append(f"  - frozen: " + ", ".join(f"`{n}`" for n in g["frozen"]["names"]))
    if S:
        o += ["", "## Smoke test (50 steps, fold 1, seed 2024, micro-batch 2 × 2 accumulation)\n"]
        for v, s in S.items():
            o.append(f"- C-{v}: peak memory {s['mem_gb']:.1f} GB, {s['sec_50_steps']:.0f} s for 50 steps including start-up ({2 * s['sec_50_steps']:.0f} s per 100 steps at that pace); step 50: real_kl {s['real_kl']:.3f}, real_emb {s['real_emb']:.3f}, "
                     f"real_trunk {s['real_trunk']:.3f}, synthetic {s['syn_total']:.3f}.")
    o.append("")
    (REP / "G0.md").write_text("\n".join(o))
    return ok


def g0():
    """Both composites in parallel, one per GPU (subprocesses), then the smoke tests, then G0.md."""
    D.mkdir(parents=True, exist_ok=True)
    ps = [subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/embedding'); import edistill; edistill.g0_one({v!r})"], cwd=REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)),
                           stdout=open(D / f"g0_{composite.NAMES[v]}.log", "a"), stderr=subprocess.STDOUT) for g, v in enumerate(VARS)]
    assert all(p.wait() == 0 for p in ps), "G0 failed (see the g0_*.log files)"
    return g0_md()


def g0_smoke():
    if True:
        ps = [subprocess.Popen([PY, "-c", f"import sys, json; sys.path.insert(0, 'scripts/embedding'); import edistill; s = edistill.smoke({v!r}); open('{D}/smoke_{composite.NAMES[v]}.json', 'w').write(json.dumps(s))"],
                               cwd=REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), stdout=open(D / f"smoke_{composite.NAMES[v]}.drv.log", "a"), stderr=subprocess.STDOUT) for g, v in enumerate(VARS)]
        assert all(p.wait() == 0 for p in ps), "smoke test failed"
        return g0_md()


# ------------------------------------------------------------------------------------------------------- refs, gap, evaluation
@__import__("functools").lru_cache(maxsize=None)
def zs_unit(v, k, kind):
    """Zero-shot (kind meas) or ceiling (kind twin) of composite v on fold k's held-out RIRs."""
    from cv_eval import unit_metrics
    G = json.loads((D / f"g0_{composite.NAMES[v]}.json").read_text())
    return unit_metrics(e1.heldout_preds(G[kind]["csv"], next(f for f in folds() if f["fold"] == k)))


def gap(v, ckpt, k, dev="cuda:0", clips_per_pair=4, batch=4):
    """dclean.gap with the composite's own teacher (its initial checkpoint) and its own sigma for L_emb."""
    from common import TRAIN_NOISE, VAL_SPEECH, PairDataset, Taps, collate, features, transform
    from eval_distill import kl, load
    f = next(x for x in folds() if x["fold"] == k)
    x = pd.read_csv(EXP / "pairs_all.csv")
    pairs = x[x.source.isin(f["heldout"]) & x.twin_path.notna()].sort_values("name").reset_index(drop=True)
    tf, sg = transform(), torch.load(sig_path(v))
    sd, sc = (sg["sigma_d"] + 1e-6).to(dev), (sg["sigma_c"] + 1e-6).to(dev)
    t, s = load("L", composite.ckpt_path(v), dev), load("L", ckpt, dev)
    tt, st = Taps(t), Taps(s)
    ds = PairDataset(pairs, VAL_SPEECH, TRAIN_NOISE, snr_range=(20.0, 20.0), seed=42, length=len(pairs) * clips_per_pair, fixed_pair=True)
    rows = []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            ks = list(range(i, min(i + batch, len(ds))))
            xt, xs, rp, _, _, _ = collate([ds[j] for j in ks]); rp = rp.to(dev)
            ot, os_ = t(features(tf, xt.to(dev)), room_params=rp), s(features(tf, xs.to(dev)), room_params=rp)
            ka, kr = kl(ot[3], os_[3]).tolist(), kl(ot[4], os_[4]).tolist()
            em, tr = (((st.z - tt.z) / sd) ** 2).mean(1).tolist(), ((st.H - tt.H).abs() / sc).mean((1, 2, 3)).tolist()
            for n, j in enumerate(ks):
                rows.append({"array": pairs.array.iloc[j % len(pairs)], "trunk": tr[n], "emb": em[n], "kl": ka[n] + kr[n]})
    d = pd.DataFrame(rows)
    o = {u: {q: float(w[q].mean()) for q in ("trunk", "emb", "kl")} | {"n_clips": len(w)} for u, w in d.groupby("array")}
    o["pooled"] = {q: float(d[q].mean()) for q in ("trunk", "emb", "kl")} | {"n_clips": len(d)}
    return o


def evaluate(v, k, s, dev="cuda:0"):
    d = rd(v, k, s)
    for st in (EVERY, STEPS):
        e1.evaluate(k, f"D-{composite.NAMES[v]}", d / f"ckpt/step{st}.tar", d / f"evals/step{st}", dev)
    p = d / f"evals/step{STEPS}/results.json"
    r = json.loads(p.read_text())
    if "gap" not in r:
        r["gap"] = gap(v, d / f"ckpt/step{STEPS}.tar", k, dev); p.write_text(json.dumps(r, indent=1, default=float))
    return r


# ------------------------------------------------------------------------------------------------------- tables and readings
def run_rows():
    rows = []
    for s in SEEDS:
        TD = e1_seeds.table(s).set_index("unit")
        for f in folds():
            k = f["fold"]
            for who, get in [(f"C-{v}", (lambda v=v: res(v, k, s))) for v in VARS] + [("E1 D", lambda: e1_seeds.res(k, "D", STEPS, s))]:
                r = get()
                if r is None:
                    continue
                for u in UNITS:
                    h = r["heldout"][u]
                    row = dict(seed=s, fold=k, unit=f"f{k}-{u}", arm=who, r=h["within_mic_r"], correct=bool(h["unit_correct"]), raw=h["raw_mae_deg"], fold_err=h["fold_mae_deg"], dist=h["dist_mae_m"],
                               edge=h["edge_fraction"], const=r["trainsrc_const"][u]["raw_mae_deg"], memo=r["train_memo"][u]["raw_mae_deg"], guard=r["synth_1000"]["angle_mae_deg"], n_clips=h["n_clips"])
                    if who.startswith("C-"):
                        v = who[2:]
                        row["guard_ok"] = r["synth_1000"]["angle_mae_deg"] <= guard_limit(v)
                        g = r.get("gap", {}).get(u)
                        if g:
                            row.update(gap_trunk=g["trunk"], gap_emb=g["emb"], gap_kl=g["kl"])
                        z, c = zs_unit(v, k, "meas")[u], zs_unit(v, k, "twin")[u]
                        row.update(zs_r=z["within_mic_r"], zs_raw=z["raw_mae_deg"], ceil_r=c["within_mic_r"], ceil_raw=c["raw_mae_deg"])
                    rows.append(row)
    return pd.DataFrame(rows)


def readings(t):
    def full(a, s):
        return len(t[(t.arm == a) & (t.seed == s)]) == 12
    if not all(full(f"C-{v}", s) for v in VARS for s in SEEDS):
        return {"complete": False}
    per = {}
    for s in SEEDS:
        x = {a: t[(t.arm == a) & (t.seed == s)].set_index("unit") for a in ("C-4c", "C-3")}
        per[s] = {"mean_r_C4c": float(x["C-4c"].r.mean()), "mean_r_C3": float(x["C-3"].r.mean()), "diff": float(x["C-4c"].r.mean() - x["C-3"].r.mean()),
                  "correct_C4c": int(x["C-4c"].correct.sum()), "correct_C3": int(x["C-3"].correct.sum()), "rev_C4c": int((x["C-4c"].r <= REV).sum()), "rev_C3": int((x["C-3"].r <= REV).sum())}
    md_ = float(np.mean([per[s]["diff"] for s in SEEDS])); pos = sum(per[s]["diff"] > 0 for s in SEEDS)
    cc, c3 = sum(per[s]["correct_C4c"] for s in SEEDS), sum(per[s]["correct_C3"] for s in SEEDS)
    rc, r3 = sum(per[s]["rev_C4c"] for s in SEEDS), sum(per[s]["rev_C3"] for s in SEEDS)
    ga = md_ >= .10 and pos >= 2 and cc >= c3 and rc <= r3
    g = t[t.arm.str.startswith("C-")].drop_duplicates(["arm", "seed", "fold"])
    bad = g[~g.guard_ok.astype(bool)]
    return {"complete": True, "G-A": {"verdict": "C-4c DISTILS BETTER" if ga else "NOT SHOWN", "mean_r_difference": md_, "positive_seeds": int(pos), "units_correct_C4c": cc, "units_correct_C3": c3,
                                      "reversals_C4c": rc, "reversals_C3": r3, "per_seed": {str(s): v for s, v in per.items()}},
            "G-B": {"verdict": "ALL RUNS WITHIN THEIR GUARD" if bad.empty else f"{len(bad)} RUN(S) OUTSIDE THE GUARD (numbers invalid)", "limits": {f"C-{v}": guard_limit(v) for v in VARS},
                    "range": {a: [float(g[g.arm == a].guard.min()), float(g[g.arm == a].guard.max())] for a in ("C-4c", "C-3") if (g.arm == a).any()},
                    "outside": [f"{r.arm} f{r.fold} s{r.seed}: {r.guard:.2f}" for r in bad.itertuples()]}}


def seed_table(t):
    S = []
    for s in SEEDS:
        for a in ("C-4c", "C-3", "E1 D"):
            x = t[(t.arm == a) & (t.seed == s)]
            if len(x) < 12:
                continue
            S.append(dict(seed=s, arm=a, r=x.r.mean(), correct=f"{int(x.correct.sum())}/12", rev=int((x.r <= REV).sum()), raw=float((x.raw * x.n_clips).sum() / x.n_clips.sum()),
                          fold_err=float((x.fold_err * x.n_clips).sum() / x.n_clips.sum()), dist=float((x.dist * x.n_clips).sum() / x.n_clips.sum()), memo=x.memo.mean(), guard=f"{x.guard.min():.2f}-{x.guard.max():.2f}"))
    return pd.DataFrame(S)


SC = [("seed", "seed", None), ("arm", "arm", None), ("mean r", "r", "+.3f"), ("units correct", "correct", None), ("reversals", "rev", None), ("raw (°)", "raw", ".1f"), ("folded (°)", "fold_err", ".1f"),
      ("distance (m)", "dist", ".2f"), ("memo raw (°)", "memo", ".1f"), ("guard (°)", "guard", None)]
UC = [("seed", "seed", None), ("unit", "unit", None), ("arm", "arm", None), ("correct", "correct", None), ("r", "r", "+.2f"), ("raw", "raw", ".1f"), ("fair median raw", "const", ".1f"), ("memo raw", "memo", ".1f"),
      ("guard", "guard", ".2f"), ("zero-shot r", "zs_r", "+.2f"), ("ceiling r", "ceil_r", "+.2f"), ("gap L_emb", "gap_emb", ".3f")]


def tables(final=False):
    t = run_rows()
    R = readings(t)
    (REP / "G1").mkdir(parents=True, exist_ok=True)
    t.to_csv(REP / "G1/runs.csv", index=False, float_format="%.4f"); (REP / "G1/readings.json").write_text(json.dumps(R, indent=1))
    n = {(v, s): int(((t.arm == f"C-{v}") & (t.seed == s)).sum() // 2) if len(t) else 0 for v in VARS for s in SEEDS}
    o = ["" if final else "# Embedding distillation, G1: interim\n",
         "Regenerated by `scripts/embedding/edistill.py tables` after every pair. Runs done (step 5 000): " + ", ".join(f"C-{v} s{s} {n[v, s]}/6" for s in SEEDS for v in VARS) + ".\n",
         "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, seed 42; judged step 5 000. E1 D = arm D of the same seed (E1, stage 4b). Guard limits: " +
         ", ".join(f"C-{v} {guard_limit(v):.2f}°" for v in VARS) + ".\n", "## Per seed\n", md(seed_table(t), SC) if len(t) else "(none yet)", "",
         "## Per unit\n", md(t.sort_values(["seed", "fold", "unit", "arm"]), UC) if len(t) else "(none yet)", "", "## Readings\n", "```json", json.dumps(R, indent=1), "```", ""]
    body = "\n".join(o)
    (REP / "G1_interim.md").write_text(body)
    return t, R, body


def final():
    t, R, body = tables(final=True)
    assert R["complete"]
    a, b = R["G-A"], R["G-B"]
    P = []
    for v in VARS:
        G = json.loads((D / f"g0_{composite.NAMES[v]}.json").read_text())
        for kind, nm in (("meas", "zero-shot (measured)"), ("twin", "teacher ceiling (HT twins)")):
            from scripts.twin_adapt.eval_ckpt import load_preds
            df = load_preds(G[kind]["csv"])
            held = set().union(*[set(e1.heldout_preds(G[kind]["csv"], f).rir_path) for f in folds()])
            P.append(dict(what=f"C-{v} {nm}, all 685 RIRs", raw=float((df.pred_angle_deg - df.gt_angle_deg).abs().mean())))
    x = t[t.arm == "C-4c"].drop_duplicates(["seed", "unit"])
    oracle = []
    for f in folds():
        G = json.loads((D / "g0_C4c.json").read_text())
        h = e1.heldout_preds(G["meas"]["csv"], f)
        g = h.groupby("rir_path").agg(t=("gt_angle_deg", "first"), pos=("mic", "first"), room=("room", "first"))
        g["key"] = g.room + "/" + g.pos
        g["med"] = g.groupby("key").t.transform("median")
        oracle.append(float((g.med - g.t).abs().mean()) * len(g) / len(g))
    for arm in ("C-4c", "C-3", "E1 D"):
        y = t[t.arm == arm]
        P.append(dict(what=f"{arm}, seeds 2024-2026", raw=float((y.raw * y.n_clips).sum() / y.n_clips.sum()), r=float(y.r.mean()), correct=f"{int(y.correct.sum())}/36", rev=f"{int((y.r <= REV).sum())}/36",
                      memo=float(y.memo.mean()), **({"gap_trunk": float(y.gap_trunk.mean()), "gap_emb": float(y.gap_emb.mean()), "gap_kl": float(y.gap_kl.mean())} if "gap_trunk" in y and y.gap_trunk.notna().any() else {})))
    c = [e1_seeds.E1_RES(f["fold"], "locked", 0)["trainsrc_const"]["pooled"] for f in folds()]
    P.append(dict(what="fair median (training-source constant per microphone)", raw=sum(q["raw_mae_deg"] * q["n_rirs"] for q in c) / sum(q["n_rirs"] for q in c)))
    P.append(dict(what="oracle median (per microphone position, held-out labels; mean over folds)", raw=float(np.mean(oracle))))
    P = pd.DataFrame(P)
    pc = [("", "what", None), ("raw (°)", "raw", ".1f"), ("mean r", "r", "+.3f"), ("units correct", "correct", None), ("reversals", "rev", None), ("memo raw (°)", "memo", ".1f"), ("gap L_trunk", "gap_trunk", ".3f"),
          ("gap L_emb", "gap_emb", ".3f"), ("gap L_KL", "gap_kl", ".3f")]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    top = ["# Does a new embedding stage distil better? (E1 arm D with the headroom composites)\n",
           "Plan: `reports/embedding/EXPERIMENTS_EMBEDDING_DISTILL.md`. Composites: G0 (`G0.md`). Judged step 5 000; readings coded in `scripts/embedding/edistill.py` before any G1 result.\n",
           "## Readings\n",
           f"- **G-A (C-4c distils better than C-3): {a['verdict']}.** Mean within-mic r difference C-4c − C-3, averaged over the seeds, {a['mean_r_difference']:+.3f} (needed ≥ +0.10), positive in {a['positive_seeds']} of 3 seeds (needed ≥ 2); "
           f"units correct {a['units_correct_C4c']}/36 vs {a['units_correct_C3']}/36 (needed not lower); reversals {a['reversals_C4c']} vs {a['reversals_C3']} (needed not higher).",
           f"- **G-B (guard): {b['verdict']}.** Limits " + ", ".join(f"{k} {v_:.2f}°" for k, v_ in b["limits"].items()) + "; ranges " + ", ".join(f"{k} {v_[0]:.2f}–{v_[1]:.2f}°" for k, v_ in b["range"].items()) +
           (f"; outside: {', '.join(b['outside'])}" if b["outside"] else "") + ".", "", "## Pooled (descriptive)\n",
           "Clip-level means over all held-out RIRs of the six folds and three seeds; r over 36 unit-runs; gap = held-out cleaning gap against the composite's own teacher on the HT twins (mean over units). "
           "The raw error is not the verdict (a constant can beat it).\n", md(P, pc), ""]
    tail = ["## Runs, commands, commit\n", "- W&B project `rec-rir-localization`, group `embedding-distill`: " + ", ".join(f"ed-{composite.NAMES[v]}-f{f['fold']}-s{s}" for s in SEEDS for f in folds() for v in VARS) + ".",
            "- Training: `train_distill.py --arm D --composite <composites/C4c.tar|C3.tar> --pairs <EXP>/e1/f<k>/pairs_train.csv --heldout Sa Sb --allow-s8 --steps 5000 --ckpt-every 2500 --sigma <distill>/sigma_<C4c|C3>.pt --seed <seed>`; "
            "queue `scripts/embedding/edistill.py queue`. Runs: `/storage/reie/experiments/embedding/distill/<C4c|C3>/f<k>/s<seed>/`.", f"- Report generated at commit {commit}.", ""]
    (REP / "distill.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail))
    print("\n".join(top))
    return R


# ------------------------------------------------------------------------------------------------------- queue
def report(v, k, s):
    from eval_distill import git_push, status_line
    r = evaluate(v, k, s)
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    t, R, _ = tables()
    other = [x for x in VARS if x != v][0]
    if res(other, k, s) is None:  # one STATUS line per pair, written by the second of the two
        print("evaluated (pair line follows with the other composite)", flush=True); return
    x = t[(t.seed == s) & (t.fold == k)].set_index(["unit", "arm"])
    parts = []
    for u in UNITS:
        q = lambda a: x.loc[(f"f{k}-{u}", a)]  # noqa: E731
        parts.append(f"{u}: " + ", ".join(f"{a} {'correct' if q(a).correct else 'NOT correct'} r {q(a).r:+.2f} raw {q(a).raw:.1f}" for a in ("C-4c", "C-3", "E1 D")))
    g = {a: x.xs(f"f{k}-A0", level=0).loc[a] for a in ("C-4c", "C-3")}
    status_line(f"Embedding distillation f{k} seed {s} (held out {'+'.join(next(f for f in folds() if f['fold'] == k)['heldout'])}) step {STEPS}: " + "; ".join(parts) +
                f"; memo raw C-4c {(g['C-4c'].memo):.1f}, C-3 {(g['C-3'].memo):.1f} (A0); guard C-4c {g['C-4c'].guard:.2f} (limit {guard_limit('4c'):.2f}), C-3 {g['C-3'].guard:.2f} (limit {guard_limit('3'):.2f}).")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "G1_interim.md", REP / "G1"], f"embedding distillation: f{k} s{s}")
    print("evaluated and reported", flush=True)


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    info = {f["fold"]: f for f in folds()}

    def train(v, k, s, gpu):
        env = env_for(gpu); d = rd(v, k, s)
        if res(v, k, s):
            return True
        if (d / "DONE").exists():
            return True
        if d.exists():
            o = d.parent / "_interrupted"; o.mkdir(exist_ok=True); d.rename(o / f"{d.name}-{int(time.time())}")
        d.mkdir(parents=True)
        f = info[k]; name = f"ed-{composite.NAMES[v]}-f{k}-s{s}"
        (d / "fold_info.json").write_text(json.dumps({"embedding_distill": composite.NAMES[v], "fold": k, "seed": s, "heldout_sources": f["heldout"], "composite": str(composite.ckpt_path(v)), "judged_step": STEPS,
                                                      "wandb_group": "embedding-distill"}, indent=1))
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--group", "embedding-distill", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow", "--tags", "embedding-distill",
                                 composite.NAMES[v], f"fold-{k}", f"seed-{s}"], cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        log(f"{composite.NAMES[v]} f{k} s{s}: training on GPU {gpu}")
        with open(d / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", "D", "--composite", str(composite.ckpt_path(v)), "--pairs", str(E1 / f"f{k}/pairs_train.csv"), "--heldout", *f["heldout"], "--allow-s8",
                                "--steps", str(STEPS), "--ckpt-every", str(EVERY), "--sigma", str(sig_path(v)), "--seed", str(s), "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"],
                               cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (d / "DONE").exists():
            return True
        sync.terminate(); log(f"{composite.NAMES[v]} f{k} s{s}: training stopped, exit {c}")
        status_line(f"Embedding distillation {composite.NAMES[v]} f{k} s{s}: training BLOCKED (exit {c}, see {d}/train.log).")
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"embedding distillation: {composite.NAMES[v]} f{k} s{s} blocked")
        return False

    evs = {0: None, 1: None}
    for s in SEEDS:
        for f in folds():
            k = f["fold"]
            th = {}
            for g, v in enumerate(VARS):
                th[v] = threading.Thread(target=lambda v=v, g=g: th.__setitem__(f"ok_{v}", train(v, k, s, g)))
                th[v].start()
            for v in VARS:
                th[v].join()
            for g, v in enumerate(VARS):
                if th.get(f"ok_{v}") and not (res(v, k, s) and "gap" in res(v, k, s)):
                    if evs[g]:
                        evs[g].wait()
                    evs[g] = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/embedding'); import edistill; edistill.report({v!r}, {k}, {s})"], cwd=REPO, env=env_for(g),
                                              stdout=open(rd(v, k, s) / "eval.log", "a"), stderr=subprocess.STDOUT)
                    log(f"{composite.NAMES[v]} f{k} s{s}: evaluation started on GPU {g}")
    for e in evs.values():
        if e:
            e.wait()
    left = [(composite.NAMES[v], f["fold"], s) for s in SEEDS for f in folds() for v in VARS if not res(v, f["fold"], s)]
    log(f"chain done; runs without a final evaluation: {left}")


if __name__ == "__main__":
    {"g0": g0, "smoke": g0_smoke, "final_stopped": final_stopped, "queue": queue, "tables": lambda: tables(), "final": final}[sys.argv[1]]()


def final_stopped():
    """QUEUE 21 stopped after seed 2024 (planner and author, 2026-12-22): G-A 'not shown, stopped after seed 2024' with the seed-2024
    numbers; G-B over every run that has a step-5000 evaluation; the extra seed-2025 runs descriptive."""
    t, R, body = tables(final=True)
    s4 = t[t.seed == 2024]
    q = {a: s4[s4.arm == a] for a in ("C-4c", "C-3", "E1 D")}
    assert all(len(v) == 12 for v in q.values()), {a: len(v) for a, v in q.items()}
    g = t[t.arm.str.startswith("C-")].drop_duplicates(["arm", "seed", "fold"])
    bad = g[~g.guard_ok.astype(bool)]
    extra = t[(t.seed != 2024) & t.arm.str.startswith("C-")].drop_duplicates(["arm", "seed", "fold"])
    ga = ("**G-A (C-4c distils better than C-3): NOT SHOWN, stopped after seed 2024** (planner and author, 2026-12-22). Seed 2024, 12 units: mean within-mic r "
          + ", ".join(f"{a} {v.r.mean():+.2f}" for a, v in q.items()) + "; units correct " + ", ".join(f"{a} {int(v.correct.sum())}/12" for a, v in q.items())
          + "; reversals (r ≤ −0.5) " + ", ".join(f"{a} {int((v.r <= REV).sum())}" for a, v in q.items()) + ".")
    gb = (f"**G-B (guard): {'ALL RUNS WITHIN THEIR GUARD' if bad.empty else f'{len(bad)} RUN(S) OUTSIDE THE GUARD (numbers invalid)'}** over the {len(g)} runs with a step-5000 evaluation. Limits "
          + ", ".join(f"C-{v} {guard_limit(v):.2f}°" for v in VARS) + "; ranges " + ", ".join(f"{a} {g[g.arm == a].guard.min():.2f}–{g[g.arm == a].guard.max():.2f}°" for a in ("C-4c", "C-3"))
          + (f"; outside: {', '.join(f'{r.arm} f{r.fold} s{r.seed}: {r.guard:.2f}' for r in bad.itertuples())}" if not bad.empty else "") + ".")
    ex = ("Extra runs (descriptive, not part of any reading): " + ", ".join(f"{r.arm} f{r.fold} s{r.seed}" for r in extra.sort_values(["seed", "fold", "arm"]).itertuples()) + ". Their per-unit numbers are in the tables below."
          if len(extra) else "")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    top = ["# Does a new embedding stage distil better? (E1 arm D with the headroom composites) — stopped after seed 2024\n",
           "Plan: `reports/embedding/EXPERIMENTS_EMBEDDING_DISTILL.md`. Composites: `G0.md`. Stopped by the planner and the author after seed 2024 (QUEUE 21, 2026-12-22 13:50Z); the head checks of item 21b "
           "(`sensitivity.md`) explain why. Judged step 5 000.\n", "## Readings\n", "- " + ga, "- " + gb, "", ex, ""]
    tail = ["## Runs, commands, commit\n", "- W&B project `rec-rir-localization`, group `embedding-distill`, runs `ed-<C4c|C3>-f<k>-s<seed>`.",
            "- Training: `train_distill.py --arm D --composite <composites/C4c.tar|C3.tar> ... --seed <seed>`; queue `scripts/embedding/edistill.py queue` (stopped). Runs: `/storage/reie/experiments/embedding/distill/<C4c|C3>/f<k>/s<seed>/`.",
            f"- Report generated at commit {commit} (`edistill.py final_stopped`).", ""]
    (REP / "distill.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail))
    print("\n".join(top))
    return q, g, bad, extra
