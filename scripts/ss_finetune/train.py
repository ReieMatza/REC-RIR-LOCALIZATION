#!/usr/bin/env python3
"""F1 fine-tunes of the full model from the locked best.tar (plan reports/soundspaces/EXPERIMENTS_SS_FINETUNE.md), one GPU per arm.

  train.py --arm fmix|fctrl --steps S --out DIR [--smoke]

The step (losses, AMP, clipping) and the validation are the locked trainer's own (trainer_RecRIR.Trainer._train_epoch / _validation_epoch), with the
locked config except: lr 1e-4, cosine to 1e-6 over S, warm start = locked best.tar, and the RIR list + label table of the arm. Effective batch 4 as the
locked config (2 GPUs x 2 there, 1 GPU x 4 here; no accumulation needed). All parameters trainable, BatchNorm in train mode, as the locked training.
Data: the concatenated epochs 1, 2, ... of the locked sampler (seed 2022) cut into 10 blocks of S/10 steps; both arms get the same speech, per-item seeds and
order; only the RIR list differs. Validation (locked validation list) before step 0 and after every block: logged, never used for selection. last.tar = step S.
retain_graph is off (on in the locked config): each graph has one backward, so the gradients are the same, and a batch of 4 then fits beside the previous step.
Workers send numpy arrays through pipes, because /dev/shm is 64 MB here.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import toml
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
from trainer_inferencer.trainer_RecRIR import Trainer  # noqa: E402
from trainer_inferencer.utils import initialize_module, set_optimizer  # noqa: E402

CONFIG = REPO / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml"
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
CORPUS = Path("/storage/reie/data/soundspaces/corpus")
BLOCKS = 10


def to_numpy(batch):
    return [np.stack([x.numpy() for x in c]) if torch.is_tensor(c[0]) else list(c) for c in zip(*batch)]  # default_collate would use /dev/shm


class Loader:
    """Batches given as lists of (index, seed); arrays cross the process boundary through pipes."""

    def __init__(self, ds, blocks, workers):
        self.blocks, self.b = blocks, 0
        self.dl = DataLoader(ds, batch_sampler=self, num_workers=workers, prefetch_factor=4, persistent_workers=True, collate_fn=to_numpy)
        self.view = _View(self)

    def __iter__(self):  # as batch sampler, in the main process
        return iter(self.blocks[self.b])

    def __len__(self):
        return len(self.blocks[self.b])


class _View:
    def __init__(self, p):
        self.p = p

    def __len__(self):
        return len(self.p)

    def __iter__(self):
        for b in self.p.dl:
            yield [torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in b]


def train_blocks(sampler, bs, steps):
    out, ep = [], 0
    while len(out) < steps:
        ep += 1; sampler.set_epoch(ep); it = list(sampler)
        out += [it[i:i + bs] for i in range(0, len(it) - bs + 1, bs)]  # drop_last, as the locked loader
    k = steps // BLOCKS
    return [out[i * k:(i + 1) * k] for i in range(BLOCKS)]


class FT(Trainer):
    def _save(self, name, block):
        torch.save({"epoch": block, "steps": self.steps, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict()}, Path(self.ckpt_dir) / name)

    def fit(self, tr, save_dir):
        self._set_valid_mode(); self._validation_epoch(0)
        for b in range(BLOCKS):
            tr.b = b; t = time.time()
            self._set_train_mode(); self._train_epoch(b + 1)
            t1 = time.time(); self._set_valid_mode(); m = self._validation_epoch(b + 1)
            self._save(f"step{self.steps}.tar", b + 1)
            self.logger.info(f"block {b + 1}/{BLOCKS} step {self.steps} lr {self.optimizer.param_groups[0]['lr']:.3g} scale {self.scaler.get_scale():.0f} "
                             f"validation angle + 10 x distance {m:.3f}; train {t1 - t:.0f} s, validation {time.time() - t1:.0f} s")
        self._save("last.tar", BLOCKS); (save_dir / "DONE").write_text(f"{self.steps}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["fmix", "fctrl"]); ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--wandb", default="online"); ap.add_argument("--retain_graph", action="store_true", help="test only")
    ap.add_argument("--bs", type=int, help="test only")
    a = ap.parse_args(); assert a.steps % BLOCKS == 0 and not (a.out / "ckpt").exists(), a.out
    torch.set_float32_matmul_precision("high")
    cfg = toml.load(CONFIG); seed = cfg["meta"]["seed"]; assert seed == 2024
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.update(WORLD_SIZE="1", RANK="0", LOCAL_RANK="0")
    torch.cuda.set_device(0); dist.init_process_group("nccl", init_method=f"file://{a.out.resolve()}.pg{os.getpid()}", rank=0, world_size=1)

    dl = cfg["dataloader"]["args"]; dl.update(rank=0, num_workers=0)
    if a.arm == "fmix":
        dl["rir_pathlist"][0] = str(CORPUS / "fmix-train-rir.txt"); dl["localization_csv"] = str(CORPUS / "fmix_localization.csv")
    cfg["optimizer"]["args"]["lr"] = 1e-4; cfg["scheduler"]["args"] = dict(T_max=a.steps, eta_min=1e-6)
    cfg["trainer"]["train"]["retain_graph"] = a.retain_graph
    cfg["meta"].update(save_dir=str(a.out), start_ckpt=str(LOCKED), arm=a.arm, steps=a.steps, config_path=str(CONFIG))
    cfg["wandb"].update(name=f"ss-finetune-{a.arm}", group="ss-finetune", tags=["ss-finetune", a.arm], notes="EXPERIMENTS_SS_FINETUNE.md F1", mode="disabled" if a.smoke else a.wandb)
    os.environ["WANDB_NAME"] = cfg["wandb"]["name"]
    model = initialize_module(cfg["model"]["path"], args=cfg["model"]["args"])
    data = initialize_module(cfg["dataloader"]["path"], args=dl); bs = [a.bs or dl["batchsize"][0], *dl["batchsize"][1:]]
    blocks = train_blocks(data.train_dataloader.sampler, bs[0], a.steps)
    vi = list(data.valid_dataloader.sampler); vb = [vi[i:i + bs[1]] for i in range(0, len(vi) - bs[1] + 1, bs[1])]
    tr, va = Loader(data.train_dataloader.dataset, blocks, a.workers), Loader(data.valid_dataloader.dataset, [vb[:48] if a.smoke else vb], 6)
    opt, sch = set_optimizer(model, cfg["optimizer"], cfg["scheduler"])
    a.out.mkdir(parents=True, exist_ok=True)
    t = FT(dist, 0, cfg, False, model, opt, sch, tr.view, va.view, str(LOCKED))
    ref = torch.load(LOCKED, map_location="cpu", weights_only=False)["model"]; now = t.model.state_dict()
    assert set(ref) == set(now) and all(torch.equal(ref[k], now[k].cpu()) for k in ref), "warm start is not the locked model"
    assert all(p.requires_grad for p in t.model.parameters())
    n = sum(p.numel() for p in t.model.parameters()); print(f"arm {a.arm}: {n} parameters, all trainable; {a.steps} steps of batch {bs[0]}; validation {len(va)} batches", flush=True)
    if a.smoke:
        return smoke(t, tr, va, a)
    (a.out / "run_info.json").write_text(json.dumps(dict(arm=a.arm, steps=a.steps, batch=bs[0], lr=1e-4, eta_min=1e-6, seed=seed, n_parameters=n, rir_list=dl["rir_pathlist"][0], start=str(LOCKED)), indent=1))
    t.fit(tr, a.out)


def smoke(t, tr, va, a):
    if a.bs:  # retain_graph on/off must give the same weights
        for b in range(2):
            tr.b = b; t._set_train_mode(); t._train_epoch(b + 1)
        return torch.save({k: v.cpu() for k, v in t.model.state_dict().items()}, a.out / "w.pt")
    k = a.steps // BLOCKS; bad = ss = tot = 0
    for b in range(BLOCKS):  # timing per block; the first ones include the worker start
        tr.b = b; torch.cuda.synchronize(); t0 = time.time(); t._set_train_mode(); t._train_epoch(b + 1); torch.cuda.synchronize()
        print(f"SMOKE {a.arm} steps {b * k}-{(b + 1) * k}: {(time.time() - t0) / k * 100:.1f} s per 100 steps; peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; scale {t.scaler.get_scale():.0f}", flush=True)
    tr.b = 0
    for x in tr.view:
        ss += sum("/soundspaces/" in p for p in x[4]); tot += len(x[4]); bad += int((x[5] < 0).sum() + (x[6] < 0).sum() + (x[7].abs().sum(1) == 0).sum())
    t0 = time.time(); t._set_valid_mode(); m = t._validation_epoch(1)
    print(f"SMOKE {a.arm} validation {len(va)} of 384 batches {time.time() - t0:.1f} s, metric {m:.2f}; SoundSpaces share {ss}/{tot}; items without label or metadata {bad}; lr {t.optimizer.param_groups[0]['lr']:.3g}", flush=True)


if __name__ == "__main__":
    main(); dist.destroy_process_group()
