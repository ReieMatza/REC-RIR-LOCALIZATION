#!/usr/bin/env python3
"""Embedding headroom test, stage H1 (reports/embedding/EXPERIMENTS_EMBEDDING_HEADROOM.md): heads trained from scratch on the cached x_CTF.

  train --variant {4a,4b,4c,3,2,1} --seed S   -> /storage/reie/experiments/embedding/H1/<variant>_s<seed>/{results.json, curve.csv, best.pt}
  tables                                       -> reports/embedding/H1_interim.md (and H1/table.csv)
  final                                        -> reports/embedding/headroom.md (reading at the top)

Every variant: embedding stage (below) -> the locked architecture from scratch: FiLM on the embedding (film_conditioner), angle head
dim -> 512 -> 256 -> 181 (ReLU, FiLM after each hidden layer, dropout 0.2 as the locked angle_drop1/2), distance head FiLM -> dim -> 53;
FiLM generators 7 -> 14 -> 2 x width with identity initialisation (model/RecRIR.py FiLMConditioner). Losses: Gaussian-smoothed CE,
angle sigma 10 classes, distance sigma 2, weights 1. AdamW lr 5e-4, weight decay 0.01 (torch default; the locked config sets none),
cosine to 1e-6 over 30 epochs of the cached training set (train_s11 + train_s12 = 2 clips per RIR), batch 256, gradient clipping 1.0, fp32.
Selection: the epoch with the best validation angle MAE + 10 x distance MAE. Test (5 000 standard clips) and dEchorate evaluated once, at that epoch.
Metrics as the locked trainer: angle MAE = |argmax class - label class| in degrees (1 deg classes), distance MAE = |class diff| x 0.25 m.
Folded angle error: min(|p - t|, |(180 - p) - t|). dEchorate: per-clip predictions against the raw labels, E1 unit metrics per array and pooled.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/distill")]
CACHE = Path("/storage/reie/experiments/embedding/cache")
OUT = Path("/storage/reie/experiments/embedding/H1")
REP = REPO / "reports/embedding"
VARIANTS = ("4a", "4b", "4c", "3", "2", "1")
NF, H, NR = 257, 96, 7
EPOCHS, BATCH, LR = 30, 256, 5e-4


def film(dim):
    from model.RecRIR import FiLMConditioner
    return FiLMConditioner(NR, dim, identity_init=True)


class AttnPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln, self.w = nn.LayerNorm(H), nn.Linear(H, 1)

    def forward(self, x):  # [B, N, H] -> [B, H]
        a = torch.softmax(self.w(self.ln(x)).squeeze(-1), dim=1)
        return (a.unsqueeze(-1) * x).sum(1)


class Dilated(nn.Module):
    """4a: learned frequency-position embedding, 7 residual dilated blocks with FiLM, attention pooling over frequency."""

    def __init__(self):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(NF, H) * .02)
        self.blocks = nn.ModuleList()
        for d in (1, 2, 4, 8, 16, 32, 64):
            self.blocks.append(nn.ModuleDict({"ln": nn.LayerNorm(H), "c1": nn.Conv1d(H, H, 3, dilation=d, padding=d), "c2": nn.Conv1d(H, H, 1), "film": film(H)}))
        self.pool = AttnPool()

    def forward(self, x, rp):  # x [B, F, H]
        x = x + self.pos
        for b in self.blocks:
            y = b["c2"](F.gelu(b["c1"](b["ln"](x).transpose(1, 2)))).transpose(1, 2)
            g, be = b["film"](rp)
            x = x + g.unsqueeze(1) * y + be.unsqueeze(1)
        return self.pool(x)


def dct_matrix(n):
    """Orthonormal DCT-II matrix [n, n] (row k = coefficient k)."""
    i = torch.arange(n, dtype=torch.float64)
    m = torch.cos(math.pi / n * (i[None, :] + .5) * i[:, None])
    m[0] *= math.sqrt(1 / n); m[1:] *= math.sqrt(2 / n)
    return m.float()


class DilatedDCT(nn.Module):
    """4b: 4a plus a delay view (|DCT-II| coefficients 1-128 over frequency, two convolutions, attention pooling); concat -> 96."""

    def __init__(self):
        super().__init__()
        self.a = Dilated()
        self.register_buffer("dct", dct_matrix(NF)[1:129])
        self.c1, self.c2, self.ln, self.pool = nn.Conv1d(H, H, 3, padding=1), nn.Conv1d(H, H, 3, padding=1), nn.LayerNorm(H), AttnPool()
        self.proj = nn.Linear(2 * H, H)

    def forward(self, x, rp):
        e1 = self.a(x, rp)
        c = torch.einsum("kf,bfh->bkh", self.dct, x).abs()  # [B, 128, H]
        y = F.gelu(self.c2(F.gelu(self.c1(c.transpose(1, 2))))).transpose(1, 2)
        return self.proj(torch.cat([e1, self.pool(self.ln(y))], -1))


class Transf(nn.Module):
    """4c: frequency-position embedding, 2 pre-norm Transformer layers (FiLM after each), final LayerNorm, attention pooling."""

    def __init__(self):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(NF, H) * .02)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(H, 4, 384, dropout=.1, activation="gelu", batch_first=True, norm_first=True) for _ in range(2)])
        self.films = nn.ModuleList([film(H) for _ in range(2)])
        self.ln, self.pool = nn.LayerNorm(H), AttnPool()

    def forward(self, x, rp):
        x = x + self.pos
        for l, f in zip(self.layers, self.films):
            x = l(x)
            g, b = f(rp)
            x = g.unsqueeze(1) * x + b.unsqueeze(1)
        return self.pool(self.ln(x))


class Current(nn.Module):
    """3: Embedding1DConv exactly as model/RecRIR.py (with its two FiLM generators)."""

    def __init__(self):
        super().__init__()
        from model.RecRIR import Embedding1DConv
        self.e = Embedding1DConv(H, kernel_size=5, film_post_conv1=film(H), film_post_conv2=film(H))

    def forward(self, x, rp):
        return self.e(x.unsqueeze(2), room_params=rp)


class MeanStd(nn.Module):
    def forward(self, x, rp):
        return torch.cat([x.mean(1), x.std(1)], -1)


class Mean(nn.Module):
    def forward(self, x, rp):
        return x.mean(1)


class Net(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.emb = {"4a": Dilated, "4b": DilatedDCT, "4c": Transf, "3": Current, "2": MeanStd, "1": Mean}[variant]()
        d = 2 * H if variant == "2" else H
        self.film_conditioner, self.film_angle_1, self.film_angle_2, self.film_radius = film(d), film(512), film(256), film(d)
        self.angle_fc1, self.angle_fc2, self.angle_fc3 = nn.Linear(d, 512), nn.Linear(512, 256), nn.Linear(256, 181)
        self.drop1, self.drop2 = nn.Dropout(.2), nn.Dropout(.2)
        self.radius_head = nn.Linear(d, 53)

    def forward(self, x, rp):
        e = self.emb(x, rp)
        g, b = self.film_conditioner(rp); e = g * e + b
        a = torch.relu(self.angle_fc1(e)); g, b = self.film_angle_1(rp); a = self.drop1(g * a + b)
        a = torch.relu(self.angle_fc2(a)); g, b = self.film_angle_2(rp); a = self.drop2(g * a + b)
        g, b = self.film_radius(rp)
        return self.angle_fc3(a), self.radius_head(g * e + b)


# ------------------------------------------------------------------------------------------------------- data
def load(name):
    d = CACHE / name
    return torch.from_numpy(np.load(d / "x.npy")), torch.from_numpy(np.load(d / "room.npy")), pd.read_csv(d / "labels.csv")


def predict(net, x, rp, dev, bs=1024):
    net.eval(); pa, pr = [], []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            a, r = net(x[i:i + bs].to(dev).float(), rp[i:i + bs].to(dev))
            pa.append(a.argmax(1).cpu()); pr.append(r.argmax(1).cpu())
    return torch.cat(pa).numpy(), torch.cat(pr).numpy()


def synth_metrics(pa, pr, lab):
    t = lab.angle_class.values
    return {"angle_mae_deg": float(np.abs(pa - t).mean()), "distance_mae_m": float(np.abs(pr - lab.radius_class.values).mean() * .25),
            "folded_angle_deg": float(np.minimum(np.abs(pa - t), np.abs(180 - pa - t)).mean()), "n": len(t)}


def dech_metrics(pa, pr, lab):
    from cv_eval import unit_metrics
    df = lab.copy()
    df["pred_angle_deg"], df["pred_radius_m"] = pa.astype(float), pr * .25
    df["gt_angle_deg"], df["gt_radius_m"] = df.angle_deg, df.radius_m
    u = unit_metrics(df)
    return {k: {q: v[q] for q in ("raw_mae_deg", "fold_mae_deg", "dist_mae_m", "edge_fraction", "within_mic_r", "pair_order_acc", "n_rirs", "n_clips") if q in v} for k, v in u.items()}


def train(variant, seed, dev="cuda:0"):
    from model.lossF import GaussianLabelSmoothingLoss
    out = OUT / f"{variant}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    xs, rs, ls = zip(*(load(n) for n in ("train_s11", "train_s12")))
    xtr, rtr = torch.cat(xs), torch.cat(rs)
    atr, ctr = torch.tensor(np.concatenate([l.angle_class.values for l in ls])), torch.tensor(np.concatenate([l.radius_class.values for l in ls]))
    assert (atr >= 0).all() and (ctr >= 0).all()
    xv, rv, lv = load("val")
    print(f"data loaded {time.time() - t0:.0f} s: train {tuple(xtr.shape)}, val {tuple(xv.shape)}", flush=True)
    net = Net(variant).to(dev)
    n_emb = sum(p.numel() for p in net.emb.parameters())
    n_all = sum(p.numel() for p in net.parameters())
    la, lr_ = GaussianLabelSmoothingLoss(181, 10.0).to(dev), GaussianLabelSmoothingLoss(53, 2.0).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01)
    spe = math.ceil(len(xtr) / BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * spe, eta_min=1e-6)
    g = torch.Generator().manual_seed(seed)
    wb = None
    try:
        import wandb
        wb = wandb.init(project="rec-rir-localization", group="embedding", name=f"h1-{variant}-s{seed}", id=f"h1-{variant}-s{seed}", resume="allow", dir=str(out),
                        config={"variant": variant, "seed": seed, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "params_embedding": n_emb, "params_total": n_all})
    except Exception as e:
        print("W&B unavailable:", repr(e), flush=True)
    curve, best = [], None
    for ep in range(1, EPOCHS + 1):
        net.train(); perm = torch.randperm(len(xtr), generator=g); tl, tn = 0.0, 0
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            a, r = net(xtr[idx].to(dev, non_blocking=True).float(), rtr[idx].to(dev))
            loss = la(a, atr[idx].to(dev)) + lr_(r, ctr[idx].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tl += float(loss) * len(idx); tn += len(idx)
        pa, pr = predict(net, xv, rv, dev)
        m = synth_metrics(pa, pr, lv); m["metric"] = m["angle_mae_deg"] + 10 * m["distance_mae_m"]
        row = {"epoch": ep, "train_loss": tl / tn, **{f"val_{k}": v for k, v in m.items()}, "sec": time.time() - t0}
        curve.append(row); print(json.dumps(row), flush=True)
        if wb:
            wb.log(row)
        if best is None or m["metric"] < best["metric"]:
            best = {"epoch": ep, **m}; torch.save(net.state_dict(), out / "best.pt")
    pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)
    net.load_state_dict(torch.load(out / "best.pt"))
    xt, rt, lt = load("test")
    r = {"variant": variant, "seed": seed, "params_embedding": n_emb, "params_total": n_all, "selected_epoch": best["epoch"], "val": best,
         "test": synth_metrics(*predict(net, xt, rt, dev), lt)}
    for name in ("dech_meas", "dech_twin"):
        x, rp, lab = load(name)
        r[name] = dech_metrics(*predict(net, x, rp, dev), lab)
    r["gap_raw_meas_minus_twin"] = {k: r["dech_meas"][k]["raw_mae_deg"] - r["dech_twin"][k]["raw_mae_deg"] for k in r["dech_meas"]}
    r["seconds"] = time.time() - t0
    (out / "results.json").write_text(json.dumps(r, indent=1, default=float))
    if wb:
        wb.summary.update({"test_angle_mae": r["test"]["angle_mae_deg"], "test_distance_mae": r["test"]["distance_mae_m"], "selected_epoch": best["epoch"]}); wb.finish()
    print("done", json.dumps({k: r[k] for k in ("selected_epoch", "test")}), flush=True)


# ------------------------------------------------------------------------------------------------------- reports
def results():
    R = {}
    for p in sorted(OUT.glob("*_s*/results.json")):
        r = json.loads(p.read_text()); R[(r["variant"], r["seed"])] = r
    return R


def table(R):
    rows = []
    for (v, s), r in R.items():
        rows.append(dict(head=v, seed=s, params=r["params_embedding"], epoch=r["selected_epoch"], val=r["val"]["metric"], val_angle=r["val"]["angle_mae_deg"], val_dist=r["val"]["distance_mae_m"],
                         test_angle=r["test"]["angle_mae_deg"], test_dist=r["test"]["distance_mae_m"], test_fold=r["test"]["folded_angle_deg"],
                         meas_raw=r["dech_meas"]["pooled"]["raw_mae_deg"], meas_fold=r["dech_meas"]["pooled"]["fold_mae_deg"], meas_dist=r["dech_meas"]["pooled"]["dist_mae_m"],
                         meas_edge=r["dech_meas"]["pooled"]["edge_fraction"], meas_r=r["dech_meas"]["pooled"]["within_mic_r"], meas_order=r["dech_meas"]["pooled"]["pair_order_acc"],
                         twin_raw=r["dech_twin"]["pooled"]["raw_mae_deg"], twin_r=r["dech_twin"]["pooled"]["within_mic_r"], gap=r["gap_raw_meas_minus_twin"]["pooled"],
                         gap_A0=r["gap_raw_meas_minus_twin"]["A0"], gap_A1=r["gap_raw_meas_minus_twin"]["A1"]))
    t = pd.DataFrame(rows)
    if len(t):
        t["order"] = t["head"].map({v: i for i, v in enumerate(VARIANTS)}); t = t.sort_values(["seed", "order"]).drop(columns="order")
    return t


COLS = [("head", "head", None), ("seed", "seed", None), ("embedding params", "params", ",d"), ("selected epoch", "epoch", None), ("val metric", "val", ".3f"), ("test angle (°)", "test_angle", ".3f"),
        ("test distance (m)", "test_dist", ".4f"), ("test folded (°)", "test_fold", ".3f"), ("dEchorate measured raw (°)", "meas_raw", ".1f"), ("folded", "meas_fold", ".1f"), ("distance (m)", "meas_dist", ".2f"),
        ("edge", "meas_edge", ".3f"), ("within-mic r", "meas_r", "+.2f"), ("order acc", "meas_order", ".2f"), ("HT twin raw (°)", "twin_raw", ".1f"), ("twin r", "twin_r", "+.2f"),
        ("gap measured − twin (°)", "gap", "+.1f"), ("gap A0", "gap_A0", "+.1f"), ("gap A1", "gap_A1", "+.1f")]


def md(t, cols):
    o = ["| " + " | ".join(c for c, _, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in t.to_dict("records"):
        o.append("| " + " | ".join("–" if pd.isna(r.get(k)) else (format(r[k], f) if f else str(r[k])) for _, k, f in cols) + " |")
    return "\n".join(o)


def check_text():
    c = json.loads((CACHE / "check.json").read_text())
    t, d = c["test"], c["dech_meas"]
    return (f"Cache check: the locked embedding stage and heads on the cached test features give {t['angle_mae_deg']:.3f}° / {t['distance_mae_m']:.4f} m (reference 19.557° / 0.258 m; "
            f"{'pass' if t['pass'] else 'FAIL'}); on the dEchorate measured cache, {d['first_100_angle_class_equal']}/100 angle classes and {d['first_100_radius_class_equal']}/100 distance classes of the first 100 clips "
            f"equal the direct forward pass ({d['all_angle_class_equal']}/{d['n_compared']} over all clips; angle MAE difference {d['angle_mae_cache_vs_direct_deg']:+.3f}°; {'pass' if d['pass'] else 'FAIL'}).")


def tables():
    R = results(); t = table(R)
    REP.mkdir(exist_ok=True); (REP / "H1").mkdir(exist_ok=True); t.to_csv(REP / "H1/table.csv", index=False, float_format="%.4f")
    o = ["# Embedding headroom test, H1: interim\n", "Regenerated by `scripts/embedding/heads.py tables` after every head. Heads trained from scratch on the cached locked-model x_CTF "
         "(train 2 × 100 000 clips, validation 5 000, test = the 5 000 standard-protocol clips; dEchorate: 685 ID RIRs × 20 clips, clamped metadata, SNR 20 dB, seed 42). "
         "Test numbers at the validation-selected epoch. Test angle/distance as the locked metric (class-level); dEchorate per clip against the raw labels, per-RIR medians for r and order.\n",
         check_text(), "", md(t, COLS) if len(t) else "(no head yet)", ""]
    (REP / "H1_interim.md").write_text("\n".join(o))
    return R, t


def final():
    R, t = tables()
    need = [(v, 2024) for v in VARIANTS]
    assert all(k in R for k in need), "not all heads of seed 2024 are in"
    star = min(("4a", "4b", "4c"), key=lambda v: R[(v, 2024)]["val"]["metric"])
    assert (star, 2025) in R and ("3", 2025) in R, "confirmation runs missing"
    d = {s: R[("3", s)]["test"]["angle_mae_deg"] - R[(star, s)]["test"]["angle_mae_deg"] for s in (2024, 2025)}
    D = (d[2024] + d[2025]) / 2
    reading = "BOTTLENECK" if D >= 3 and all(v > 0 for v in d.values()) else "MODEST" if D >= 1 else "NO HEADROOM"
    if D >= 3 and not all(v > 0 for v in d.values()):
        reading = "MODEST (Δ ≥ 3° but 4* not better in both seeds)"
    dd = {s: R[(star, s)]["test"]["distance_mae_m"] - R[("3", s)]["test"]["distance_mae_m"] for s in (2024, 2025)}
    ctl = R[("3", 2024)]["test"]["angle_mae_deg"]
    e3 = R[("3", 2024)]["test"]["angle_mae_deg"]
    o = ["# Embedding headroom test: does a better embedding stage localize better?\n",
         "Plan: `reports/embedding/EXPERIMENTS_EMBEDDING_HEADROOM.md`. Heads trained from scratch on the cached locked-model x_CTF; the locked model is unchanged.\n",
         f"## Reading: **{reading}**\n",
         f"- 4\\* = **{star}** (best validation metric of 4a, 4b, 4c at seed 2024: " + ", ".join(f"{v} {R[(v, 2024)]['val']['metric']:.3f}" for v in ("4a", "4b", "4c")) + ").",
         f"- Δ = test angle MAE of 3 − 4\\*: seed 2024 {d[2024]:+.3f}°, seed 2025 {d[2025]:+.3f}°; mean **{D:+.3f}°** (bottleneck ≥ 3° and better in both seeds; modest 1–3°; no headroom < 1°).",
         f"- Distance: 4\\* − 3 = {dd[2024]:+.4f} m (2024), {dd[2025]:+.4f} m (2025)" + (" — **flag: more than 0.03 m worse**" if max(dd.values()) > .03 else " (not flagged; flag if > 0.03 m worse)") + ".",
         f"- Control 3 against the locked model: {ctl:.3f}° vs 19.557° ({ctl - 19.557:+.3f}°)" + (" — **more than 2° apart; the cache setup differs from the locked training**" if abs(ctl - 19.557) > 2 else "") + ".",
         f"- What today's convolutions add (seed 2024, test angle): 1 − 3 = {R[('1', 2024)]['test']['angle_mae_deg'] - e3:+.3f}°, 2 − 3 = {R[('2', 2024)]['test']['angle_mae_deg'] - e3:+.3f}° (positive: 3 is better).",
         "", check_text(), "", "## All heads\n",
         "Test at the validation-selected epoch (class-level locked metric). dEchorate zero-shot, descriptive: 685 ID RIRs × 20 clips, clamped metadata, SNR 20 dB, seed 42; measured and HT twin; gap = measured − twin raw error.\n",
         md(t, COLS), "", "## Per array (dEchorate)\n"]
    rows = []
    for (v, s), r in R.items():
        for u in ("A0", "A1"):
            rows.append(dict(head=v, seed=s, array=u, meas_raw=r["dech_meas"][u]["raw_mae_deg"], meas_r=r["dech_meas"][u]["within_mic_r"], meas_order=r["dech_meas"][u]["pair_order_acc"],
                             twin_raw=r["dech_twin"][u]["raw_mae_deg"], twin_r=r["dech_twin"][u]["within_mic_r"], gap=r["gap_raw_meas_minus_twin"][u]))
    o += [md(pd.DataFrame(rows), [("head", "head", None), ("seed", "seed", None), ("array", "array", None), ("measured raw", "meas_raw", ".1f"), ("measured r", "meas_r", "+.2f"), ("order", "meas_order", ".2f"),
                                  ("twin raw", "twin_raw", ".1f"), ("twin r", "twin_r", "+.2f"), ("gap", "gap", "+.1f")]), "",
          "## Runs and commands\n", "- `scripts/embedding/cache.py {test,val,train_s11,train_s12,dech_meas,dech_twin,check}`; `scripts/embedding/heads.py train --variant V --seed S`; `heads.py final`.",
          "- W&B project `rec-rir-localization`, group `embedding`: " + ", ".join(f"h1-{v}-s{s}" for (v, s) in R) + ".", ""]
    (REP / "headroom.md").write_text("\n".join(o))
    print("\n".join(o[:9]))
    return reading, star, d, D


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "tables", "final"])
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.variant, a.seed, a.device)
    elif a.cmd == "tables":
        tables()
    else:
        final()
