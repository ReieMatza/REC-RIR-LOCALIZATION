#!/usr/bin/env python3
"""ID-distill stage 8: D-diff training (EXPERIMENTS_ID_DISTILL.md, amendments E1, E2).

Arm D of E1 (train_distill.py --arm D: same frozen parts, teacher, sigma_HT, optimizer, schedule, clipping, fp16) with:
  - real micro-batches of a "pair of pairs": two training recordings A, B with the same wall configuration, array and microphone
    and different sources, sharing the speech segment, the noise segment and the noise gain (computed for A as D computes it);
    the student hears the measured A and B, the teacher their HT twins;
  - real loss = D's three terms (L_KL tau = 2, L_emb, L_trunk; weight 1; averaged over the two clips) + lambda * L_diff,
    L_diff = mean over the 96 dimensions of ((dz_s - dz_t) / sigma_delta)^2, dz = z(A) - z(B) at the L_emb tap;
  - micro-batches alternate real (A, B), synthetic (two clips of the locked corpus, the original losses, averaged over the two);
    with 2-step accumulation every optimizer step sees 2 real + 2 synthetic clips.
Relative weight: D sums one synthetic and one real clip per micro-batch and divides by the accumulation (2), so one optimizer step
has gradient mean(synthetic) + mean(real) over its 2 + 2 clips. Here each micro-batch's loss is a mean over its two clips and is NOT
divided by the accumulation, so one step has the same gradient mean(synthetic) + mean(real) (+ lambda * L_diff).
Checkpoints <out>/ckpt/step{N}.tar (model only), <out>/DONE at the end. No resume (an interrupted run is rerun from the start).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.functional as AF
from torch.amp import GradScaler, autocast

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/distill")]
from common import LOCKED, TRAIN_NOISE, TRAIN_SPEECH, PairDataset, Taps, build_model, features, load_state, locked_cfg, transform  # noqa: E402
from train_distill import SynthItems, kl_term, set_trainable  # noqa: E402


class PairOfPairs(PairDataset):
    """Item k -> (xt [2,1,T], xs [2,1,T], rp [2,7], angle classes [2], radius classes [2], (iA, iB)) for recordings A, B."""

    def __init__(self, pairs, speech_txt, noise_txt, snr_range=(5.0, 20.0), seq_len=4.0, seed=2024, length=10 ** 9, fixed=None):
        super().__init__(pairs, speech_txt, noise_txt, snr_range=snr_range, seq_len=seq_len, seed=seed, length=length)
        p = self.pairs
        key = (p.room + "/" + p.mic).values
        self.partners = [np.flatnonzero((key == key[i]) & (p.source.values != p.source.values[i])) for i in range(len(p))]
        self.anchors = np.array([i for i in range(len(p)) if len(self.partners[i])])
        self.fixed = fixed  # evaluation: list of (iA, iB); item k uses fixed[k % len(fixed)]

    def stats(self):
        p = self.pairs
        combos = {}
        for i in self.anchors:
            for j in self.partners[i]:
                combos.setdefault(p.room[i] + "/" + p.mic[i], set()).add(tuple(sorted((p.source[i], p.source[j]))))
        per_mic = pd.Series({k: len(v) for k, v in combos.items()})
        return {"recordings": len(p), "without_partner": int(len(p) - len(self.anchors)), "positions_with_pairs": len(combos),
                "source_combinations_per_position": {"min": int(per_mic.min()), "median": float(per_mic.median()), "max": int(per_mic.max()), "total": int(per_mic.sum())}}

    def _load(self, row):
        d = np.load(row.twin_path)
        rir = torch.tensor(d["rir"][0, 0], dtype=torch.float32)
        tgt = torch.tensor(d["rir_target"][0, 0], dtype=torch.float32)
        dp = torch.tensor(d["rir_dp"][0, 0], dtype=torch.float32)
        s = rir.abs().max()
        return d, rir / s, tgt / s, dp / s

    def __getitem__(self, k):
        h = self.h
        rng = np.random.default_rng([self.seed, int(k)])
        if self.fixed is not None:
            ia, ib = self.fixed[k % len(self.fixed)]
        else:
            ia = int(self.anchors[int(rng.integers(len(self.anchors)))])
            ib = int(self.partners[ia][int(rng.integers(len(self.partners[ia])))])
        sp = self.speech[int(rng.integers(len(self.speech)))]
        nz = self.noise[int(rng.integers(len(self.noise)))]
        snr = float(rng.uniform(*self.snr_range))
        source = h.load_wav(sp, h.sr, None, rng)
        if source.abs().max() > 0:
            source = source / source.abs().max()
        source, _, _ = h.cut_or_pad(source, self.seq_len, False, rng)
        dA, rirA, tgtA, dpA = self._load(self.pairs.iloc[ia])
        dB, rirB, tgtB, dpB = self._load(self.pairs.iloc[ib])
        rp = h._apply_volume_mode(h._extract_room_params(dA), str(self.pairs.twin_path.iloc[ia]), rng)
        rpB = h._apply_volume_mode(h._extract_room_params(dB), str(self.pairs.twin_path.iloc[ib]), rng)
        direct = AF.fftconvolve(source, dpA, mode="full")
        direct, b, e = h.cut_or_pad(direct, self.seq_len, False, rng)  # crop chosen for A, applied to B as well
        sig = [AF.fftconvolve(source, x, mode="full")[b:e] for x in (rirA, tgtA, rirB, tgtB)]
        n = min(len(x) for x in sig)
        sig = [x[:n] for x in sig]
        noise = h.load_wav(nz, h.sr, None, rng)
        noise, _, _ = h.cut_or_pad(noise, (n + 1) / h.sr, True, rng)
        noise = noise[..., :n]
        gain = (10 ** (-snr / 10) * direct.pow(2).mean() / (noise.pow(2).mean() + h.eps)).sqrt()
        noise = noise * gain
        xs_a, xt_a, xs_b, xt_b = [(x + noise) / ((x + noise).abs().max() + h.eps) for x in sig]
        lab = lambda r: (h._angle_to_class(float(r.angle_deg)), h._radius_to_class(float(r.radius_m)))  # noqa: E731
        (aa, ra), (ab, rb) = lab(self.pairs.iloc[ia]), lab(self.pairs.iloc[ib])
        return (torch.stack([xt_a, xt_b]).unsqueeze(1), torch.stack([xs_a, xs_b]).unsqueeze(1), torch.stack([rp, rpB]),
                torch.tensor([aa, ab]), torch.tensor([ra, rb]), (ia, ib))


def sigma_diff(pairs, n=2000, batch=4, dev="cuda:0", seed=7):
    """Per-dimension std of dz_t = z_teacher(twin A) - z_teacher(twin B) over n pairs of pairs (SNR U[5, 20], training lists)."""
    tf, t = transform(), build_model(False)
    load_state(t, LOCKED); t = t.to(dev).eval(); taps = Taps(t)
    ds = PairOfPairs(pairs, TRAIN_SPEECH, TRAIN_NOISE, seed=seed)
    D = []
    with torch.no_grad():
        for i in range(0, n, batch):
            it = [ds[j] for j in range(i, min(i + batch, n))]
            xt = torch.cat([x[0] for x in it]).to(dev); rp = torch.cat([x[2] for x in it]).to(dev)
            with autocast(dtype=torch.float16, device_type="cuda"):
                t(features(tf, xt), room_params=rp)
            z = taps.z.float().view(len(it), 2, -1)
            D.append((z[:, 0] - z[:, 1]).cpu())
    D = torch.cat(D)
    return D.std(0), ds.stats(), len(D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--heldout", nargs="*", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sigma", required=True)
    ap.add_argument("--sigma-diff", required=True)
    ap.add_argument("--lambda-diff", type=float, required=True)
    ap.add_argument("--extra-info", default=None)
    a = ap.parse_args()
    assert a.accum == 2, "the alternation real / synthetic assumes 2-step accumulation"
    out = Path(a.out); (out / "ckpt").mkdir(parents=True, exist_ok=True); (out / "log").mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.set_float32_matmul_precision("high")

    cfg = locked_cfg(); tcfg = cfg["trainer"]["train"]
    from model.lossF import GaussianLabelSmoothingLoss
    from trainer_inferencer.trainer_RecRIR import lossF_RIMag
    n_ang = int(cfg["model"]["args"]["num_angles"])
    n_rad = int(float(cfg["model"]["args"]["max_rad_value"]) / float(cfg["dataloader"]["args"]["rad_resolution"])) + 1
    ang_loss = GaussianLabelSmoothingLoss(n_ang, float(tcfg["angle_label_smoothing_sigma"])).to(dev)
    rad_loss = GaussianLabelSmoothingLoss(n_rad, float(tcfg["radius_label_smoothing_sigma"])).to(dev)
    w = {k: float(tcfg[f"loss_w_{k}"]) for k in ("cln", "rvb", "rec", "angle", "radius")}
    clip = float(tcfg["clip_grad_norm_value"]); tf = transform()

    student = build_model(False); load_state(student, LOCKED); student = student.to(dev)
    names_train, names_frozen = set_trainable(student, "D")
    bn_eval = [m for n, m in student.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert [n for n, m in student.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)] == ["embedding_1dconv.bn1"]
    s_taps = Taps(student)
    teacher = build_model(False); load_state(teacher, LOCKED); teacher = teacher.to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    t_taps = Taps(teacher)
    sg = torch.load(a.sigma); sig_d, sig_c = (sg["sigma_d"] + 1e-6).to(dev), (sg["sigma_c"] + 1e-6).to(dev)
    sig_D = (torch.load(a.sigma_diff)["sigma_delta"] + 1e-6).to(dev)

    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=1e-6)
    scaler = GradScaler()
    pairs = pd.read_csv(a.pairs).sort_values("name").reset_index(drop=True)
    assert not pairs.source.isin(a.heldout).any()
    real_ds = PairOfPairs(pairs, TRAIN_SPEECH, TRAIN_NOISE, seed=a.seed)
    info = {"arm": "Ddiff", "lambda_diff": a.lambda_diff, "trainable_params": sum(p.numel() for p in params), "total_params": sum(p.numel() for p in student.parameters()),
            "trainable_tensors": len(names_train), "frozen_tensors": len(names_frozen), "frozen_names": names_frozen, "steps": a.steps, "accum": a.accum,
            "micro_batches": "alternating: real pair of pairs (2 clips), synthetic (2 clips)", "lr": a.lr, "seed": a.seed, "teacher": str(LOCKED),
            "sigma": a.sigma, "sigma_diff": a.sigma_diff, "clip_grad_norm_value": clip, "loss_weights_synthetic": w, "tau": 2.0, "heldout": a.heldout,
            "train_pairs": {"n": len(pairs), "file": a.pairs, **real_ds.stats()}, "cmd": " ".join(sys.argv)}
    if a.extra_info:
        info.update(json.loads(Path(a.extra_info).read_text()))
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "frozen_names"}, indent=1), flush=True)

    syn_ds = SynthItems(a.seed)
    def stack(b):
        o = []
        for q in range(len(b[0])):
            v = [x[q] for x in b]
            o.append(torch.stack(v) if torch.is_tensor(v[0]) else torch.tensor(v) if isinstance(v[0], (int, float)) else v)
        return o
    syn_it = iter(torch.utils.data.DataLoader(range(a.steps * 2), batch_size=2, num_workers=a.workers, prefetch_factor=2, collate_fn=lambda b: stack([syn_ds[j] for j in b])))
    real_it = iter(torch.utils.data.DataLoader(range(a.steps), batch_size=1, num_workers=a.workers, prefetch_factor=2, collate_fn=lambda b: real_ds[b[0]]))

    def save(path):
        tmp = str(path) + ".tmp"; torch.save({"model": student.state_dict(), "steps": step, "arm": "Ddiff"}, tmp); os.replace(tmp, path)

    logf = open(out / "log/metrics.jsonl", "a", buffering=1)
    student.train()
    for m in bn_eval:
        m.eval()
    acc, cnt, bad, t0, step = {}, {}, 0, time.time(), 0
    opt.zero_grad(set_to_none=True)
    while step < a.steps:
        if (out / "STOP").exists():
            break
        terms = {}
        # ---- real micro-batch: pair of pairs
        xt, xs, rp, _, _, _ = next(real_it)
        xt, xs, rp = xt.to(dev), xs.to(dev), rp.to(dev)
        with autocast(dtype=torch.float16, device_type="cuda"):
            _, _, _, la, lr_ = student(features(tf, xs), room_params=rp)
            with torch.no_grad():
                lta, ltr = teacher(features(tf, xt), room_params=rp)[3:5]
            z_t, H_t, z_s, H_s = t_taps.z.float(), t_taps.H.float(), s_taps.z.float(), s_taps.H.float()
            terms["real_emb"] = (((z_s - z_t) / sig_d) ** 2).mean()
            terms["real_trunk"] = ((H_s - H_t).abs() / sig_c).mean()
            terms["real_kl_angle"], terms["real_kl_radius"] = kl_term(lta, la), kl_term(ltr, lr_)
            terms["real_kl"] = terms["real_kl_angle"] + terms["real_kl_radius"]
            terms["real_diff"] = ((((z_s[0] - z_s[1]) - (z_t[0] - z_t[1])) / sig_D) ** 2).mean()
            real = terms["real_kl"] + terms["real_emb"] + terms["real_trunk"] + a.lambda_diff * terms["real_diff"]
        terms["real_total"] = real
        if not torch.isfinite(real):
            bad += 1
        scaler.scale(real).backward()
        # ---- synthetic micro-batch: two clips, original losses, mean over the two
        noisy, rev, dp, _, _, ac, rc, rp_syn = next(syn_it)
        with autocast(dtype=torch.float16, device_type="cuda"):
            ys, yc, yr, la, lr_ = student(features(tf, noisy.to(dev)), room_params=rp_syn.to(dev))
            tgt = tf.stft(dp.to(dev), output_type="complex").to(dtype=torch.complex64)
            rvb = tf.stft(rev.to(dev), output_type="complex").to(dtype=torch.complex64)
            est_s, est_c, est_r = [tf.postprocess(y).to(dtype=torch.complex64) for y in (ys, yc, yr)]
            recon = torchaudio.functional.convolve(tgt, est_c, mode="full")[..., : tgt.shape[-1]]
            per = []
            for i in range(noisy.shape[0]):
                t_ = {"syn_cln": lossF_RIMag(est_s[i:i + 1], tgt[i:i + 1]), "syn_rvb": lossF_RIMag(est_r[i:i + 1], rvb[i:i + 1]), "syn_rec": lossF_RIMag(recon[i:i + 1], rvb[i:i + 1])}
                acs, rcs = ac[i].view(1).to(dev), rc[i].view(1).to(dev)
                t_["syn_angle"] = ang_loss(la[i:i + 1], acs) if acs.item() >= 0 else la.sum() * 0
                t_["syn_radius"] = rad_loss(lr_[i:i + 1], rcs) if rcs.item() >= 0 else lr_.sum() * 0
                per.append(t_)
            for k in per[0]:
                terms[k] = sum(p[k] for p in per) / len(per)
            syn = sum(w[k[4:]] * terms[k] for k in ("syn_cln", "syn_rvb", "syn_rec", "syn_angle", "syn_radius"))
        terms["syn_total"] = syn
        if not torch.isfinite(syn):
            bad += 1
        scaler.scale(syn).backward()
        bad = bad if not (torch.isfinite(real) and torch.isfinite(syn)) else 0
        if bad >= 100:
            (out / "FAILED").write_text(f"non-finite loss at step {step}\n"); print("FAILED: non-finite loss", flush=True); break
        terms["loss"] = real + syn
        for k, v in terms.items():
            acc[k] = acc.get(k, 0.0) + float(v.detach()); cnt[k] = cnt.get(k, 0) + 1
        gn = torch.nn.utils.clip_grad_norm_(params, clip)  # as the locked trainer and train_distill.py: on the scaled gradients
        sc = scaler.get_scale()
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1; sched.step()
        if step % 50 == 0:
            rec = {"step": step, "lr": opt.param_groups[0]["lr"], "grad_scale": sc, "grad_norm_scaled": float(gn), "grad_norm_unscaled": float(gn) / sc,
                   "sec": time.time() - t0, "mem_gb": torch.cuda.max_memory_allocated(dev) / 2 ** 30}
            rec.update({k: v / cnt[k] for k, v in acc.items()}); acc, cnt = {}, {}
            logf.write(json.dumps(rec) + "\n")
            if step % 500 == 0:
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if step % a.ckpt_every == 0:
            save(out / f"ckpt/step{step}.tar"); print(f"checkpoint step {step} ({(time.time() - t0) / 3600:.2f} h)", flush=True)
    if step >= a.steps:
        (out / "DONE").write_text(f"{step}\n")
    print("exit at step", step, flush=True)


if __name__ == "__main__":
    main()
