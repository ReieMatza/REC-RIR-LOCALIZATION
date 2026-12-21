#!/usr/bin/env python3
"""Distillation pilot: train one arm (D, L or Dfilm). reports/distill/EXPERIMENTS_DISTILL.md + ANSWERS.md.

Student = copy of the locked model; teacher = the locked model (eval, no gradients; arms D and Dfilm only).
Every micro-batch has 2 clips (per-GPU batch 2): 1 synthetic clip of the locked training corpus (original
losses: cln + rvb + rec, RIMag; Gaussian-smoothed angle and distance CE; weights 1 as in the locked config) and
1 real clip of a training pair (S0, S1, S2, S6 of A0/A1), the student hearing the measured version:
  D, Dfilm   L_KL (tau = 2, angle + distance) + L_emb + L_trunk against the teacher on the twin version;
  L          the original angle and distance losses with the true labels.
2-step gradient accumulation -> effective batch 4 (2 synthetic + 2 real). AdamW lr 1e-4, cosine to 1e-6 over
20 000 optimizer steps, fp16 autocast + GradScaler, gradient clipping as the locked trainer does it
(clip_grad_norm_(1) on the scaled gradients, then scaler.step; trainer_inferencer/trainer_RecRIR.py), seed 2024.
Frozen in every arm: angle_fc*, radius_head (and their FiLM film_angle_1, film_angle_2, film_radius);
embedding_1dconv.bn1 in eval mode. D and L: every FiLM generator frozen. Dfilm: trunk, embedding and
film_conditioner FiLM trainable, plus the 9 new identity-initialised sites (film_early_*).
Checkpoint every 2 500 optimizer steps: <out>/ckpt/step{N}.tar (model only) + <out>/ckpt/latest.tar (with
optimizer, scheduler, scaler and data position, for --resume). The arm stops early on a non-finite loss
(100 consecutive micro-batches) or when <out>/STOP exists (written by the evaluation watcher when the synthetic
guard rule fires).

D-big / L-big (reports/distill-big/EXPERIMENTS_DISTILL_BIG.md): --pairs <pairs_train.csv> --balance group
--kl-groups G1 --sigma <file> --steps 7500. The real clip is drawn one third from each group; D-big uses
L_KL + L_emb + L_trunk on G1 clips and L_emb + L_trunk on the other groups; L-big the true labels on all.

Distill-CV (reports/distill-cv/EXPERIMENTS_DISTILL_CV.md): --pairs <fold pairs_train.csv> --heldout Sa Sb
--steps 5000 --extra-info <fold json>. Arms D and L as in the pilot; DL = D's three terms plus L's angle and distance
losses with the true labels (all weights 1). The fold's held-out sources and S8 must not occur in the pairs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fnn
import torchaudio
from torch.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EXP, LOCKED, PROJECT, TRAIN_NOISE, TRAIN_SOURCES, TRAIN_SPEECH, PairDataset, Taps,  # noqa: E402
                    build_model, collate, features, load_state, locked_cfg, pair_table, transform)

HEAD_PREFIXES = ("angle_fc", "radius_head.", "film_angle_1.", "film_angle_2.", "film_radius.")
# D-clean (id-distill stage 6): also frozen, everything after ctf_layers[-1] on the localization path
CLEAN_PREFIXES = ("weight_layer.", "embedding_1dconv.", "film_conditioner.")
TAU = 2.0


def set_trainable(model, arm: str):
    names_train, names_frozen = [], []
    for n, p in model.named_parameters():
        frozen = (n.startswith(HEAD_PREFIXES) or (arm == "Dclean" and n.startswith(CLEAN_PREFIXES))) and arm != "Lfull"
        if "film" in n.lower() and arm in ("D", "L", "Dclean"):
            frozen = True
        p.requires_grad = not frozen
        (names_frozen if frozen else names_train).append(n)
    # every module of the heads and their FiLM must be frozen
    if arm == "Lfull":  # id-distill stage 9: every parameter trains (BatchNorm statistics stay frozen through eval mode)
        assert all(p.requires_grad for p in model.parameters())
    else:
        assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES))
    if arm == "Dclean":  # nothing downstream of ctf_layers[-1] on the localization path may train
        assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES + CLEAN_PREFIXES) or "film" in n.lower())
    return names_train, names_frozen


class SynthItems(torch.utils.data.Dataset):
    """Micro-batch j -> one synthetic training clip of the locked corpus: speech index drawn from rng([seed, j]),
    item seed = seed * 1000003 + j (MyDataset draws RIR, noise, SNR, crops from PCG64(item seed + index))."""

    def __init__(self, seed):
        from dataset.dataset_RecRIR import MyDataset
        a = locked_cfg()["dataloader"]["args"]
        self.ds = MyDataset(str(PROJECT / a["src_pathlist"][0]), str(PROJECT / a["rir_pathlist"][0]),
                            str(PROJECT / a["noise_pathlist"][0]), snr_range=a["snr_range"], seq_len=a["seq_lenlist"][0],
                            sr=16000, shuffle=True, noisy_proportion=a["noisy_proportion"],
                            localization_csv=a["localization_csv"],
                            localization_csv_columns=tuple(a["localization_csv_columns"]),
                            num_angles=a["num_angles"], max_rad_value=a["max_rad_value"],
                            rad_resolution=a["rad_resolution"], use_room_conditioning=True,
                            volume_mode=a.get("volume_mode", "drop"))
        self.seed = seed

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, j):
        idx = int(np.random.default_rng([self.seed, int(j)]).integers(len(self.ds)))
        return self.ds[(idx, self.seed * 1000003 + int(j))]


def _one(ds):
    return lambda b: ds[b[0]]


def _batched(ds):
    return lambda b: collate([ds[b[0]]])


def loader(ds, start, n, workers, fn):
    """Micro-batch j -> fn(ds)([j]); a plain index range, so --resume continues the same stream."""
    return iter(torch.utils.data.DataLoader(range(start, n), batch_size=1, num_workers=workers, prefetch_factor=2,
                                            collate_fn=fn(ds), persistent_workers=False))


def kl_term(lt, ls):
    pt = Fnn.log_softmax(lt.float() / TAU, -1)
    ps = Fnn.log_softmax(ls.float() / TAU, -1)
    return TAU ** 2 * (pt.exp() * (pt - ps)).sum(-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["D", "L", "Dfilm", "DL", "Dclean", "Lfull"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pairs", default=None, help="training pairs CSV (D-big); default: pilot pairs S0,S1,S2,S6 A0/A1")
    ap.add_argument("--balance", default=None, help="column to balance the real draws over (D-big: group)")
    ap.add_argument("--kl-groups", nargs="*", default=None, help="groups with L_KL (D-big: G1); default: all")
    ap.add_argument("--sigma", default=str(EXP / "sigma.pt"))
    ap.add_argument("--heldout", nargs="*", default=None, help="distill-cv: held-out sources of the fold (asserted absent)")
    ap.add_argument("--allow-s8", action="store_true", help="id-distill E1: S8 pairs that pass the filter may be in training")
    ap.add_argument("--composite", default=None, help="embedding distillation: composite checkpoint (scripts/embedding/composite.py) as student start and teacher")
    ap.add_argument("--lambda-trunk", type=float, default=1.0, help="id-distill D-clean: weight of L_trunk (the only real-clip loss)")
    ap.add_argument("--extra-info", default=None, help="JSON file merged into run_info.json (distill-cv fold description)")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")

    cfg = locked_cfg()
    tcfg = cfg["trainer"]["train"]
    from model.lossF import GaussianLabelSmoothingLoss
    from trainer_inferencer.trainer_RecRIR import lossF_RIMag
    n_ang = int(cfg["model"]["args"]["num_angles"])
    n_rad = int(float(cfg["model"]["args"]["max_rad_value"]) / float(cfg["dataloader"]["args"]["rad_resolution"])) + 1
    ang_loss = GaussianLabelSmoothingLoss(n_ang, float(tcfg["angle_label_smoothing_sigma"])).to(dev)
    rad_loss = GaussianLabelSmoothingLoss(n_rad, float(tcfg["radius_label_smoothing_sigma"])).to(dev)
    w = {k: float(tcfg[f"loss_w_{k}"]) for k in ("cln", "rvb", "rec", "angle", "radius")}
    clip = float(tcfg["clip_grad_norm_value"])
    tf = transform()

    if a.composite:  # embedding distillation (reports/embedding/EXPERIMENTS_EMBEDDING_DISTILL.md): student and teacher = the composite
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "embedding"))
        import composite as comp
        assert a.arm == "D", "composites are distilled with arm D only"
        student = comp.load(a.composite).to(dev)
        names_train, names_frozen = comp.set_trainable(student)
        bn_names = [n for n, m in student.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        assert set(bn_names) <= {"bb.embedding_1dconv.bn1", "net.emb.e.bn1"}, bn_names
    else:
        student = build_model(a.arm == "Dfilm")
        load_state(student, LOCKED, allow_missing_prefixes=("film_early_",) if a.arm == "Dfilm" else ())
        student = student.to(dev)
        names_train, names_frozen = set_trainable(student, a.arm)
        bn_names = [n for n, m in student.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        assert bn_names == ["embedding_1dconv.bn1"], "unexpected BatchNorm layers"
    bn_eval = [m for n, m in student.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    s_taps = Taps(student)
    teacher = t_taps = sig_d = sig_c = None
    if a.arm in ("D", "Dfilm", "DL", "Dclean"):
        if a.composite:
            teacher = comp.load(a.composite).to(dev).eval()
        else:
            teacher = build_model(False)
            load_state(teacher, LOCKED)
            teacher = teacher.to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad = False
        t_taps = Taps(teacher)
        sg = torch.load(a.sigma)
        sig_d = (sg["sigma_d"] + 1e-6).to(dev)
        sig_c = (sg["sigma_c"] + 1e-6).to(dev)

    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=1e-6)
    scaler = GradScaler()
    n_tr = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in student.parameters())
    info = {"arm": a.arm, "trainable_params": n_tr, "total_params": n_all, "trainable_tensors": len(names_train),
            "frozen_tensors": len(names_frozen), "frozen_names": names_frozen,
            "film_trainable": [n for n in names_train if "film" in n.lower()],
            "bn_eval": bn_names, "composite": a.composite, "steps": a.steps, "accum": a.accum, "micro_batch": 2,
            "lr": a.lr, "seed": a.seed, "teacher": str(LOCKED) if teacher is not None else None,
            "train_pairs": None, "clip_grad_norm_value": clip, "loss_weights_synthetic": w, "tau": TAU,
            "cmd": " ".join(sys.argv), "lambda_trunk": a.lambda_trunk if a.arm == "Dclean" else None}

    if a.pairs and a.heldout is not None:  # distill-cv fold
        import pandas as pd
        pairs = pd.read_csv(a.pairs)
        banned = list(a.heldout) + ([] if a.allow_s8 else ["S8"])
        assert not pairs.source.isin(banned).any(), f"one of {banned} in the training pairs"
        info["train_pairs"] = {"n": int(len(pairs)), "file": a.pairs, "heldout": a.heldout,
                               "by_source": pairs.source.value_counts().sort_index().to_dict(),
                               "by_source_array": {f"{s_}_{r_}": int(n_) for (s_, r_), n_ in
                                                   pairs.groupby(["source", pairs.mic.str[:2]]).size().items()}}
    elif a.pairs:
        import pandas as pd
        pairs = pd.read_csv(a.pairs)
        assert not pairs.source.isin(["S3", "S7", "S8"]).any() or (pairs[pairs.source.isin(["S3", "S7", "S8"])].tree == "but-all").all()
        assert not ((pairs.tree == "dechorate-arr01") & (pairs.array == "A0")).any()
        info["train_pairs"] = {"n": int(len(pairs)), "file": a.pairs,
                               "by_group": pairs.group.value_counts().sort_index().to_dict()}
    else:
        pairs = pair_table(TRAIN_SOURCES)
        info["train_pairs"] = {"n": int(len(pairs)), "by_source": pairs.source.value_counts().sort_index().to_dict()}
    info.update(balance=a.balance, kl_groups=a.kl_groups, sigma=a.sigma if teacher is not None else None)
    if a.extra_info:
        info.update(json.loads(Path(a.extra_info).read_text()))
    print(json.dumps({k: v for k, v in info.items() if k != "frozen_names"}, indent=1), flush=True)
    step = 0
    if a.resume and (out / "ckpt/latest.tar").exists():
        st = torch.load(out / "ckpt/latest.tar", map_location="cpu", weights_only=False)
        student.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        step = int(st["steps"])
        print(f"resumed at step {step}", flush=True)
    else:
        (out / "run_info.json").write_text(json.dumps(info, indent=1))

    total_micro = a.steps * a.accum
    syn_it = loader(SynthItems(a.seed), step * a.accum, total_micro, a.workers, _one)
    real_ds = PairDataset(pairs, TRAIN_SPEECH, TRAIN_NOISE, snr_range=(5.0, 20.0), seq_len=4.0, seed=a.seed,
                          balance_col=a.balance)
    real_it = loader(real_ds, step * a.accum, total_micro, a.workers, _batched)

    def train_mode():
        student.train()
        for m in bn_eval:
            m.eval()

    def save(path, full):
        obj = {"model": student.state_dict(), "steps": step, "arm": a.arm}
        if a.composite:
            obj["composite"] = student.variant
        if full:
            obj.update(optimizer=opt.state_dict(), scheduler=sched.state_dict(), scaler=scaler.state_dict())
        tmp = str(path) + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    logf = open(out / "log/metrics.jsonl", "a", buffering=1)
    train_mode()
    acc, cnt = {}, {}
    bad = 0
    t0 = time.time()
    micro = step * a.accum
    opt.zero_grad(set_to_none=True)
    while step < a.steps:
        if (out / "STOP").exists():
            print(f"STOP file found at step {step}: {(out / 'STOP').read_text().strip()}", flush=True)
            break
        noisy, rev, dp, _, _, ac, rc, rp_syn = next(syn_it)
        xt, xs, rp_real, a_real, r_real, kk = next(real_it)
        grp = real_ds.group_of(kk[0]) if a.balance else None
        use_kl = a.kl_groups is None or grp in a.kl_groups
        with autocast(dtype=torch.float16, device_type="cuda"):
            x_in = torch.cat([noisy.unsqueeze(0), xs], 0).to(dev)  # [2, 1, T]
            rp = torch.cat([rp_syn.unsqueeze(0), rp_real], 0).to(dev)
            ys, yc, yr, la, lr_ = student(features(tf, x_in), room_params=rp)
            # synthetic clip (index 0): original losses
            tgt = tf.stft(dp.unsqueeze(0).to(dev), output_type="complex").to(dtype=torch.complex64)
            rvb = tf.stft(rev.unsqueeze(0).to(dev), output_type="complex").to(dtype=torch.complex64)
            est_s = tf.postprocess(ys[:1]).to(dtype=torch.complex64)
            est_c = tf.postprocess(yc[:1]).to(dtype=torch.complex64)
            est_r = tf.postprocess(yr[:1]).to(dtype=torch.complex64)
            recon = torchaudio.functional.convolve(tgt, est_c, mode="full")[..., : tgt.shape[-1]]
            terms = {"syn_cln": lossF_RIMag(est_s, tgt), "syn_rvb": lossF_RIMag(est_r, rvb),
                     "syn_rec": lossF_RIMag(recon, rvb)}
            acs, rcs = ac.view(1).to(dev), rc.view(1).to(dev)
            terms["syn_angle"] = ang_loss(la[:1], acs) if acs.item() >= 0 else la.sum() * 0
            terms["syn_radius"] = rad_loss(lr_[:1], rcs) if rcs.item() >= 0 else lr_.sum() * 0
            syn = (w["cln"] * terms["syn_cln"] + w["rvb"] * terms["syn_rvb"] + w["rec"] * terms["syn_rec"]
                   + w["angle"] * terms["syn_angle"] + w["radius"] * terms["syn_radius"])
            # real clip (index 1)
            if teacher is not None:
                with torch.no_grad():
                    lta_t, ltr_t = teacher(features(tf, xt.to(dev)), room_params=rp_real.to(dev))[3:5]
                    z_t, H_t = t_taps.z.float(), t_taps.H.float()
                z_s, H_s = s_taps.z[1:].float(), s_taps.H[1:].float()
                terms["real_emb"] = (((z_s - z_t) / sig_d) ** 2).mean()
                terms["real_trunk"] = ((H_s - H_t).abs() / sig_c).mean()
                real = terms["real_emb"] + terms["real_trunk"]
                if a.arm == "Dclean":  # only lambda * L_trunk trains; L_emb and L_KL are monitored
                    real = a.lambda_trunk * terms["real_trunk"]
                    terms["real_emb"] = terms["real_emb"].detach()
                    terms["mon_kl_angle"] = kl_term(lta_t, la[1:]).detach()
                    terms["mon_kl_radius"] = kl_term(ltr_t, lr_[1:]).detach()
                    terms["mon_kl"] = terms["mon_kl_angle"] + terms["mon_kl_radius"]
                elif use_kl:
                    terms["real_kl_angle"] = kl_term(lta_t, la[1:])
                    terms["real_kl_radius"] = kl_term(ltr_t, lr_[1:])
                    terms["real_kl"] = terms["real_kl_angle"] + terms["real_kl_radius"]
                    real = real + terms["real_kl"]
            if a.arm == "DL":  # plus the localization losses with the true labels (weights 1)
                terms["real_angle"] = ang_loss(la[1:], a_real.to(dev))
                terms["real_radius"] = rad_loss(lr_[1:], r_real.to(dev))
                real = real + terms["real_angle"] + terms["real_radius"]
            if teacher is None:
                terms["real_angle"] = ang_loss(la[1:], a_real.to(dev))
                terms["real_radius"] = rad_loss(lr_[1:], r_real.to(dev))
                real = w["angle"] * terms["real_angle"] + w["radius"] * terms["real_radius"]
            loss = syn + real
        terms["syn_total"], terms["real_total"], terms["loss"] = syn, real, loss
        if grp is not None:  # per-group copies of the real terms (logged averages over that group's clips)
            for k_ in [k for k in terms if k.startswith("real_")]:
                terms[f"{grp}_{k_}"] = terms[k_]
        if not torch.isfinite(loss):
            bad += 1
            if bad >= 100:
                print(f"FAILED: non-finite loss for {bad} consecutive micro-batches at step {step}", flush=True)
                (out / "FAILED").write_text(f"non-finite loss at step {step}\n")
                break
        else:
            bad = 0
        scaler.scale(loss / a.accum).backward()
        for k, v in terms.items():
            acc[k] = acc.get(k, 0.0) + float(v.detach())
            cnt[k] = cnt.get(k, 0) + 1
        micro += 1
        if micro % a.accum:
            continue
        gn = torch.nn.utils.clip_grad_norm_(params, clip)  # as the locked trainer: on the scaled gradients
        sc = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        sched.step()
        if step % 50 == 0:
            rec = {"step": step, "lr": opt.param_groups[0]["lr"], "grad_scale": sc,
                   "grad_norm_scaled": float(gn), "grad_norm_unscaled": float(gn) / sc,
                   "sec": time.time() - t0, "mem_gb": torch.cuda.max_memory_allocated(dev) / 2 ** 30}
            rec.update({k: v / cnt[k] for k, v in acc.items()})  # mean over the micro-batches that had the term
            if grp is not None or a.balance:
                rec.update({f"n_{k}": c for k, c in cnt.items() if k.endswith("real_total")})
            logf.write(json.dumps(rec) + "\n")
            acc, cnt = {}, {}
            if step % 500 == 0:
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}),
                      flush=True)
        if step % a.ckpt_every == 0:
            save(out / f"ckpt/step{step}.tar", full=False)
            save(out / "ckpt/latest.tar", full=True)
            print(f"checkpoint step {step} ({(time.time() - t0) / 3600:.2f} h)", flush=True)
    if step >= a.steps:
        (out / "DONE").write_text(f"{step}\n")
    print("exit at step", step, flush=True)


if __name__ == "__main__":
    main()
