#!/usr/bin/env python3
"""Composites for the embedding distillation (reports/embedding/EXPERIMENTS_EMBEDDING_DISTILL.md, stage G0).

A composite = the locked RecRIR (BiSpatialNet) forward up to x_CTF (the weight_layer pooling, as cached in H0), then a headroom
head (scripts/embedding/heads.py Net) on x_CTF.squeeze(2) and the same 7 metadata entries. The backbone's decoder_CTF stays attached
(y_CTF for the synthetic reconstruction losses). forward() returns (y_spch, y_CTF, y_rev, angle_logits, radius_logits) like the locked
model, so train_distill.py and scripts/eval_but.py use it unchanged.

Checkpoints: {"model": state_dict, "composite": "<variant>"}; keys "bb.*" (backbone) and "net.*" (head).
patch(): makes scripts.eval_but._load_model and eval_distill.load build a Composite for such checkpoints (anything else as before).
Taps (common.Taps) see .ctf_layers (bb.ctf_layers) and .angle_fc1 (net.angle_fc1) through properties.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/distill"), str(REPO / "scripts/embedding")]
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
H1 = Path("/storage/reie/experiments/embedding/H1")
COMP = Path("/storage/reie/experiments/embedding/distill/composites")
NAMES = {"4c": "C4c", "3": "C3"}
# backbone modules the composite does not use (the locked embedding stage and heads): frozen, outside the graph
UNUSED_BB = ("bb.embedding_1dconv.", "bb.film_embedding_conv", "bb.film_conditioner.", "bb.angle_fc", "bb.radius_head.", "bb.film_angle_", "bb.film_radius.")


class Composite(nn.Module):
    def __init__(self, variant):
        super().__init__()
        from common import build_model
        from heads import Net
        self.variant = variant
        self.bb, self.net = build_model(False), Net(variant)

    @property
    def ctf_layers(self):
        return self.bb.ctf_layers

    @property
    def angle_fc1(self):
        return self.net.angle_fc1

    def forward(self, input, return_embedding=False, room_params=None):
        m = self.bb
        x = nn.functional.pad(input, (m.padding_size[1], m.padding_size[1], m.padding_size[0], m.padding_size[0]), mode="constant", value=0)
        x = m.encoder(x).permute(0, 2, 3, 1)
        assert not m.film_early_sites
        for l in m.noise_layers:
            x = l(x)
        y_rev = m.decoder_rev(x).permute(0, 3, 1, 2)
        x_rev = x
        for l in m.spch_layers:
            x = l(x)
        y_spch = m.decoder_spch(x).permute(0, 3, 1, 2)
        x = m.compress_CTF(x, x_rev)
        crp = room_params if m.use_film_ctf_layers else None
        for l in m.ctf_layers:
            x = l(x, room_params=crp)
        B, F_ = x.shape[0], x.shape[1]
        x_CTF = (x * m.weight_layer(x)).sum(-2).unsqueeze(2)
        if return_embedding:
            return x_CTF
        al, rl = self.net(x_CTF.squeeze(2), room_params)
        y_CTF = m.decoder_CTF(x_CTF).reshape([B, F_, 2, -1]).permute(0, 2, 1, 3)
        return y_spch, y_CTF, y_rev, al, rl


def build(variant):
    """Locked backbone + headroom head <variant>, seed 2024 (H1/<variant>_s2024/best.pt)."""
    from common import load_state
    c = Composite(variant)
    load_state(c.bb, LOCKED)
    c.net.load_state_dict(torch.load(H1 / f"{variant}_s2024/best.pt", map_location="cpu"))
    return c


def ckpt_path(variant):
    return COMP / f"{NAMES[variant]}.tar"


def save_initial(variant):
    COMP.mkdir(parents=True, exist_ok=True)
    p = ckpt_path(variant)
    if not p.exists():
        torch.save({"model": build(variant).state_dict(), "composite": variant, "built_from": [str(LOCKED), str(H1 / f"{variant}_s2024/best.pt")]}, p)
    return p


def load(path, dev="cpu"):
    st = torch.load(str(path), map_location="cpu", weights_only=False)
    c = Composite(st["composite"])
    missing, unexpected = c.load_state_dict({k.replace("module.", ""): v for k, v in st["model"].items()}, strict=True), None
    return c.to(dev)


def is_composite(path):
    try:
        return "composite" in torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception:
        return False


def set_trainable(c):
    """E1 arm D mapped to the composite: trained = backbone (as D) + the head's embedding stage; frozen = the head's heads and
    film_conditioner, every FiLM generator (backbone and embedding stage), and the unused locked embedding stage and heads."""
    tr, fr = [], []
    for n, p in c.named_parameters():
        frozen = "film" in n.lower() or (n.startswith("net.") and not n.startswith("net.emb.")) or n.startswith(UNUSED_BB)
        p.requires_grad = not frozen
        (fr if frozen else tr).append(n)
    assert not any(p.requires_grad for n, p in c.named_parameters() if n.startswith(("net.angle_fc", "net.radius_head", "net.film_")) or "film" in n.lower())
    return tr, fr


_patched = False


def patch():
    """eval_but._load_model and eval_distill.load: build a Composite for composite checkpoints."""
    global _patched
    if _patched:
        return
    import eval_distill
    import scripts.eval_but as eb
    o_eb, o_ed = eb._load_model, eval_distill.load

    def eb_load(config, checkpoint_path, device):
        return load(checkpoint_path, device).eval() if is_composite(checkpoint_path) else o_eb(config, checkpoint_path, device)

    def ed_load(arm, ckpt, dev):
        return load(ckpt, dev).eval() if is_composite(ckpt) else o_ed(arm, ckpt, dev)
    eb._load_model, eval_distill.load = eb_load, ed_load
    _patched = True
