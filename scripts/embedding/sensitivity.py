#!/usr/bin/env python3
"""Head sharpness and sensitivity checks (reports/embedding/EXPERIMENTS_HEAD_SENSITIVITY.md). Evaluation only.

  capture  per fold 1-4: x_CTF of the locked backbone on the HT twins of the fold's held-out ID RIRs (the teacher), and of each student's step-5000
           checkpoint (E1 arm D, item 21 C-3, item 21 C-4c; seed 2024) on the measured held-out RIRs; E1 test protocol through scripts/eval_but.run
           (20 clips per RIR, SNR 20 dB, seed 42, validation speech quick, training noise, clamped metadata).
           The teacher's features are computed live on a held-out HT-twin tree that lists the same RIRs in the same order as the measured held-out
           tree, so every clip gets the same speech, noise and SNR (checked: same RIR and clip index row by row). The cached H0 twin features come
           from a run over all 685 RIRs, whose clip draws differ from those of the per-fold held-out trees, so they are not used for S2.
  s1       entropy and maximum probability (angle at tau 1 and 2, distance) and angle MAE of the heads on the cached HT twins and synthetic test
  s2       cross table head x residual source on x_twin and x_twin + Delta (Delta = student x_CTF - teacher x_CTF), random-norm control, scale
  report   reports/embedding/sensitivity.md (readings at the top)

KL at tau = 2 is tau^2 * KL(softmax(l_twin / tau) || softmax(l_twin+Delta / tau)), the E1 L_KL definition (angle only); the readings use ratios.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "scripts/id_distill"), str(REPO / "scripts/distill"), str(REPO)]
import composite  # noqa: E402

composite.patch()
OUT = Path("/storage/reie/experiments/embedding/sensitivity")
CACHE = Path("/storage/reie/experiments/embedding/cache")
H1 = Path("/storage/reie/experiments/embedding/H1")
IDX = Path("/storage/reie/experiments/id-distill")
TREES = Path("/storage/reie/data/id-distill-eval/e1")
HT = IDX / "stage1b/twins/HT"
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
FOLDS = (1, 2, 3, 4)
STUDENTS = {"E1 D": lambda k: IDX / f"e1/f{k}/D/ckpt/step5000.tar", "C-3": lambda k: Path(f"/storage/reie/experiments/embedding/distill/C3/f{k}/s2024/ckpt/step5000.tar"),
            "C-4c": lambda k: Path(f"/storage/reie/experiments/embedding/distill/C4c/f{k}/s2024/ckpt/step5000.tar")}
HEADS = ("locked", "3_s2024", "3_s2025", "4c_s2024", "4c_s2025")
TAU = 2.0


def twin_tree(k):
    src, dst = TREES / f"f{k}/heldout", TREES / f"f{k}/heldout_HTtwin"
    for m in src.rglob("rotated_metadata.json"):
        rel = m.parent.relative_to(src)
        q = dst / rel; q.mkdir(parents=True, exist_ok=True)
        if not (q / "rotated_metadata.json").exists():
            shutil.copyfile(HT / rel / "rotated_metadata.json", q / "rotated_metadata.json")
        if not (q / "RIR").exists():
            os.symlink((HT / rel / "RIR").resolve(), q / "RIR")
    return dst


def capture(name, ckpt, tree, out, dev):
    import scripts.eval_but as eb
    from big_eval import dech
    if (out / "x.npy").exists():
        return
    cap = {"x": [], "rp": []}
    orig = eb._load_model

    def load(config, path, device):
        m = orig(config, path, device)
        if isinstance(m, composite.Composite):
            m.net.register_forward_pre_hook(lambda mod, args: (cap["x"].append(args[0].detach().half().cpu()), cap["rp"].append(args[1].detach().cpu())) and None)
        else:
            m.embedding_1dconv.register_forward_pre_hook(lambda mod, args, kw: (cap["x"].append(args[0].detach().squeeze(2).half().cpu()), cap["rp"].append(kw["room_params"].detach().cpu())) and None, with_kwargs=True)
        return m
    eb._load_model = load
    if (out / "eval/per_entry_preds.csv").exists():
        (out / "eval/per_entry_preds.csv").unlink()
    csv = dech(ckpt, tree, out / "eval", "normal", dev)
    eb._load_model = orig
    p = pd.read_csv(csv)
    x, rp = torch.cat(cap["x"]), torch.cat(cap["rp"])
    assert len(x) == len(p), (len(x), len(p))
    p["rel"] = p.rir_path.map(lambda s: "/".join(Path(s).parts[-5:-2]))
    np.save(out / "x.npy", x.numpy()); np.save(out / "rp.npy", rp.numpy())
    p[["rel", "clip_idx", "rir_path", "gt_angle_deg", "gt_radius_m", "pred_angle_class", "pred_radius_class"]].to_csv(out / "rows.csv", index=False)
    print(name, out, len(p), flush=True)


def captures(dev="cuda:0"):
    for k in FOLDS:
        capture(f"teacher f{k}", LOCKED, twin_tree(k), OUT / f"f{k}/teacher", dev)
        for s, ck in STUDENTS.items():
            assert ck(k).exists(), ck(k)
            capture(f"{s} f{k}", ck(k), TREES / f"f{k}/heldout", OUT / f"f{k}/{s.replace(' ', '_')}", dev)


# ------------------------------------------------------------------------------------------------------- heads
def heads(dev):
    from cache import heads_locked, model
    from heads import Net
    m = model(dev)
    H = {"locked": lambda x, rp: heads_locked(m, x.unsqueeze(2), rp)}
    for h in HEADS[1:]:
        v, s = h.split("_s")
        n = Net(v); n.load_state_dict(torch.load(H1 / f"{v}_s{s}/best.pt", map_location="cpu")); n = n.to(dev).eval()
        H[h] = n
    return H


def logits(f, x, rp, dev, bs=512):
    A, R = [], []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            a, r = f(torch.as_tensor(x[i:i + bs]).to(dev).float(), torch.as_tensor(rp[i:i + bs]).to(dev).float())
            A.append(a.float().cpu()); R.append(r.float().cpu())
    return torch.cat(A), torch.cat(R)


def sharp(l, tau=1.0):
    p = torch.softmax(l / tau, -1)
    return float(-(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean()), float(p.max(-1).values.mean())


def s1(dev="cuda:0"):
    H, out = heads(dev), {}
    for setn in ("dech_twin", "test"):
        x, rp, lab = np.load(CACHE / setn / "x.npy", mmap_mode="r"), np.load(CACHE / setn / "room.npy"), pd.read_csv(CACHE / setn / "labels.csv")
        for h, f in H.items():
            a, r = logits(f, x, rp, dev)
            e1_, p1 = sharp(a, 1); e2_, p2 = sharp(a, TAU); er, pr = sharp(r, 1)
            pa = a.argmax(1).numpy()
            mae = float(np.abs(pa - lab.angle_class).mean()) if setn == "test" else float(np.abs(pa - lab.angle_deg).mean())
            out[f"{setn}|{h}"] = {"angle_entropy_t1": e1_, "angle_maxp_t1": p1, "angle_entropy_t2": e2_, "angle_maxp_t2": p2, "dist_entropy": er, "dist_maxp": pr, "angle_mae": mae, "n": len(lab)}
    (OUT / "s1.json").write_text(json.dumps(out, indent=1)); return out


def s2(dev="cuda:0"):
    from cv_eval import unit_metrics
    H = heads(dev)
    rows, scale = [], {}
    g = torch.Generator().manual_seed(42)
    for k in FOLDS:
        T = OUT / f"f{k}/teacher"
        xt, rpt, lt = np.load(T / "x.npy"), np.load(T / "rp.npy"), pd.read_csv(T / "rows.csv")
        lt["room"], lt["mic"], lt["source"] = zip(*lt.rel.str.split("/"))
        lt["array"] = lt.mic.str[:2]
        src = {}
        for s in STUDENTS:
            d = OUT / f"f{k}/{s.replace(' ', '_')}"
            xs, ls = np.load(d / "x.npy"), pd.read_csv(d / "rows.csv")
            assert (ls.rel.values == lt.rel.values).all() and (ls.clip_idx.values == lt.clip_idx.values).all(), f"clips not matched for {s} f{k}"
            assert np.allclose(np.load(d / "rp.npy"), rpt, atol=1e-5), f"metadata differ for {s} f{k}"
            src[s] = xs.astype(np.float32) - xt.astype(np.float32)
            scale.setdefault(s, []).append(np.linalg.norm(src[s].reshape(len(xt), -1), axis=1) / np.linalg.norm(xt.astype(np.float32).reshape(len(xt), -1), axis=1))
        dD = torch.from_numpy(src["E1 D"])
        nz = torch.randn(dD.shape, generator=g)
        nz = nz * (dD.flatten(1).norm(dim=1) / nz.flatten(1).norm(dim=1))[:, None, None]
        src["random (E1 D norm)"] = nz.numpy()
        for h, f in H.items():
            a0, _ = logits(f, xt, rpt, dev)
            for s, D_ in src.items():
                a1, _ = logits(f, xt.astype(np.float32) + D_, rpt, dev)
                lp0, lp1 = torch.log_softmax(a0 / TAU, -1), torch.log_softmax(a1 / TAU, -1)
                kl = (TAU ** 2 * (lp0.exp() * (lp0 - lp1)).sum(-1)).numpy()
                p0, p1 = a0.argmax(1).numpy(), a1.argmax(1).numpy()
                df = lt.copy(); df["pred_angle_deg"], df["gt_angle_deg"] = p1.astype(float), lt.gt_angle_deg
                df["pred_radius_m"], df["gt_radius_m"] = 0.0, lt.gt_radius_m
                u = unit_metrics(df)
                rows.append(dict(fold=k, head=h, residual=s, kl_sum=float(kl.sum()), n=len(kl), dang_sum=float(np.abs(p1 - p0).sum()),
                                 **{f"r_{a}": u[a]["within_mic_r"] for a in ("A0", "A1")}, **{f"correct_{a}": bool(u[a]["unit_correct"]) for a in ("A0", "A1")}))
    R = pd.DataFrame(rows)
    T = R.groupby(["head", "residual"]).agg(kl_sum=("kl_sum", "sum"), n=("n", "sum"), dang_sum=("dang_sum", "sum"), r_A0=("r_A0", "mean"), r_A1=("r_A1", "mean"),
                                             c0=("correct_A0", "sum"), c1=("correct_A1", "sum")).reset_index()
    T["kl"], T["dangle"] = T.kl_sum / T.n, T.dang_sum / T.n
    T["r"] = (T.r_A0 + T.r_A1) / 2
    T["correct"] = (T.c0 + T.c1).astype(int)
    R.to_csv(OUT / "s2_per_fold.csv", index=False); T.to_csv(OUT / "s2.csv", index=False)
    sc = {s: float(np.median(np.concatenate(v))) for s, v in scale.items()}
    (OUT / "scale.json").write_text(json.dumps(sc, indent=1))
    return T, sc


# ------------------------------------------------------------------------------------------------------- report
def report():
    s1r = json.loads((OUT / "s1.json").read_text())
    T = pd.read_csv(OUT / "s2.csv").set_index(["head", "residual"])
    sc = json.loads((OUT / "scale.json").read_text())
    kl = lambda h, s="E1 D": float(T.loc[(h, s), "kl"])  # noqa: E731
    ent = lambda h: s1r[f"dech_twin|{h}"]["angle_entropy_t1"]  # noqa: E731
    R = {}
    for s in ("2024", "2025"):
        R[s] = {"over_confident": {v: ent(f"{v}_s{s}") <= .75 * ent("locked") for v in ("3", "4c")},
                "frozen_fit_brittle": {v: kl(f"{v}_s{s}") >= 1.5 * kl("locked") for v in ("3", "4c")},
                "attention_brittle": kl(f"4c_s{s}") >= 1.5 * kl(f"3_s{s}")}
    holds = {"over-confident": {v: R["2024"]["over_confident"][v] and R["2025"]["over_confident"][v] for v in ("3", "4c")},
             "frozen-fit brittleness": {v: R["2024"]["frozen_fit_brittle"][v] and R["2025"]["frozen_fit_brittle"][v] for v in ("3", "4c")},
             "attention brittleness": R["2024"]["attention_brittle"] and R["2025"]["attention_brittle"]}
    oc, ff, ab = any(holds["over-confident"].values()), any(holds["frozen-fit brittleness"].values()), holds["attention brittleness"]
    dirs = []
    if oc:
        dirs.append("over-confident → refit heads with stronger smoothing or temperature, then re-check S1/S2 before distilling")
    if ff and not ab:
        dirs.append("frozen-fit brittleness, not attention brittleness → refit heads with feature-noise robustness, then re-check S2 before distilling")
    if ab:
        dirs.append("attention brittleness → drop 4c for distillation; only end-to-end integration remains")
    if not (oc or ff or ab):
        dirs.append("none → the cause is inside distillation (e.g. the trainable embedding stage drifting); cheap head repairs are not supported")
    yn = lambda b: "**holds**" if b else "does not hold"  # noqa: E731
    o = ["# Head sharpness and sensitivity checks\n", "Plan: `reports/embedding/EXPERIMENTS_HEAD_SENSITIVITY.md`. Evaluation only; code `scripts/embedding/sensitivity.py`.\n", "## Readings (each must hold for both head seeds)\n"]
    for v in ("3", "4c"):
        o.append(f"- **Over-confident, C-{v}:** {yn(holds['over-confident'][v])}. Twin angle entropy (τ = 1): s2024 {ent(f'{v}_s2024'):.3f}, s2025 {ent(f'{v}_s2025'):.3f} nats vs locked {ent('locked'):.3f} (limit ≤ {0.75 * ent('locked'):.3f}).")
    for v in ("3", "4c"):
        o.append(f"- **Frozen-fit brittleness, C-{v}:** {yn(holds['frozen-fit brittleness'][v])}. KL under the E1 D residual: s2024 {kl(f'{v}_s2024'):.3f}, s2025 {kl(f'{v}_s2025'):.3f} vs locked {kl('locked'):.3f} (limit ≥ {1.5 * kl('locked'):.3f}).")
    o.append(f"- **Attention brittleness:** {yn(ab)}. KL under the E1 D residual, C-4c / C-3: s2024 {kl('4c_s2024'):.3f} / {kl('3_s2024'):.3f} (× {kl('4c_s2024') / kl('3_s2024'):.2f}), "
             f"s2025 {kl('4c_s2025'):.3f} / {kl('3_s2025'):.3f} (× {kl('4c_s2025') / kl('3_s2025'):.2f}); limit × 1.5.")
    o += ["", "**Direction:** " + "; ".join(dirs) + ".", "", "## S1. Sharpness\n",
          "Cached H0 features: dEchorate HT twins (685 RIRs × 20 clips, clamped metadata, SNR 20 dB, seed 42) and the standard synthetic test (5 000 clips). Entropy in nats; MAE: synthetic class-level, twins against the raw labels.\n",
          "| set | head | angle entropy τ=1 | angle max p τ=1 | angle entropy τ=2 | angle max p τ=2 | distance entropy | distance max p | angle MAE (°) |", "|---|---|---|---|---|---|---|---|---|"]
    for setn in ("dech_twin", "test"):
        for h in HEADS:
            q = s1r[f"{setn}|{h}"]
            o.append(f"| {setn} | {h} | {q['angle_entropy_t1']:.3f} | {q['angle_maxp_t1']:.3f} | {q['angle_entropy_t2']:.3f} | {q['angle_maxp_t2']:.3f} | {q['dist_entropy']:.3f} | {q['dist_maxp']:.3f} | {q['angle_mae']:.2f} |")
    o += ["", "## S2. Sensitivity to the real residual (folds 1–4, seed 2024 students; pooled)\n",
          "Δ = student x_CTF on the measured held-out clip − locked x_CTF on the HT twin of the same RIR, same speech, noise and SNR (E1 test protocol). The teacher's features were recomputed live on a held-out HT-twin tree "
          "listing the same RIRs in the same order (rows matched by RIR and clip index; the cached H0 twins come from an all-RIR run with other clip draws). KL = τ² · KL at τ = 2 (the E1 L_KL definition), angle output. "
          "Δangle = mean |argmax change| (°). r = within-microphone r of head(x_twin + Δ), per-RIR medians, mean over the 8 units; correct out of 8.\n",
          "Scale ‖Δ‖ / ‖x_twin‖ (median over clips): " + ", ".join(f"{s} {v:.3f}" for s, v in sc.items()) + ". The random control has the norm of the E1 D residual.\n",
          "| head | residual | KL | Δangle (°) | r | units correct |", "|---|---|---|---|---|---|"]
    for h in HEADS:
        for s in ("E1 D", "C-3", "C-4c", "random (E1 D norm)"):
            q = T.loc[(h, s)]
            o.append(f"| {h} | {s} | {q.kl:.3f} | {q.dangle:.1f} | {q.r:+.2f} | {int(q.correct)}/8 |")
    o += ["", "Per fold: `/storage/reie/experiments/embedding/sensitivity/s2_per_fold.csv`.", ""]
    (REPO / "reports/embedding/sensitivity.md").write_text("\n".join(o))
    print("\n".join(o[:12]))
    return holds, dirs


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[1:]:
        {"capture": captures, "s1": s1, "s2": s2, "report": report}[c]()
