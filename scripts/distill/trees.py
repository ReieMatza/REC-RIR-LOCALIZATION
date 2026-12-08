#!/usr/bin/env python3
"""Evaluation trees for the distillation pilot (eval_but layout: <room>/<mic>/<src>/{rotated_metadata.json,RIR/*.wav}).

All under /storage/reie/data/distill-eval/ (new; existing trees are only read, through symlinks):
  meas_S3S7          measured, held-out S3 + S7, all 220 RIRs              (evaluation 1)
  meas_train         measured, training sources S0, S1, S2, S6, all RIRs   (evaluation 4)
  twin_S3S7          original `exact` twin, S3 + S7, all 220 RIRs          (evaluation 3; the 20.4 deg ceiling set)
  twin_S3S7_aligned  original `exact` twin, the 191 aligned S3 + S7 pairs  (pre-flight 1)
  target_S3S7        the pairs' `rir_target` written as wav, the 191 aligned S3 + S7 pairs (pre-flight 1 and 2)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HELDOUT, MEAS_ROOT, TRAIN_SOURCES, TWIN_ROOT, pair_table  # noqa: E402

OUT = Path("/storage/reie/data/distill-eval")


def _link_tree(name, root: Path, keep) -> Path:
    """keep(rel_parts) -> bool. Sample dirs are real directories (rglob does not follow dir symlinks)."""
    out = OUT / name
    if (out / "_complete").exists():
        return out
    n = 0
    for mp in sorted(root.rglob("rotated_metadata.json")):
        rel = mp.parent.relative_to(root)
        if not keep(rel.parts):
            continue
        d = out / rel
        d.mkdir(parents=True, exist_ok=True)
        for f in ("rotated_metadata.json", "RIR"):
            if not (d / f).exists():
                os.symlink((mp.parent / f).resolve(), d / f)
        n += 1
    assert n > 0
    (out / "_complete").write_text(str(n))
    return out


def build():
    ho = pair_table(HELDOUT)
    aligned = {tuple(r.split("/")) for r in ho.rel}  # (room, mic, src)
    t = {}
    t["meas_S3S7"] = _link_tree("meas_S3S7", MEAS_ROOT, lambda p: p[-1] in HELDOUT)
    t["meas_train"] = _link_tree("meas_train", MEAS_ROOT, lambda p: p[-1] in TRAIN_SOURCES)
    t["twin_S3S7"] = _link_tree("twin_S3S7", TWIN_ROOT, lambda p: p[-1] in HELDOUT)
    t["twin_S3S7_aligned"] = _link_tree("twin_S3S7_aligned", TWIN_ROOT, lambda p: tuple(p) in aligned)
    out = OUT / "target_S3S7"
    if not (out / "_complete").exists():
        for r in ho.itertuples():
            d = out / r.rel
            (d / "RIR").mkdir(parents=True, exist_ok=True)
            meta = MEAS_ROOT / r.rel / "rotated_metadata.json"
            if not (d / "rotated_metadata.json").exists():
                os.symlink(meta.resolve(), d / "rotated_metadata.json")
            z = np.load(r.twin_path)
            sf.write(d / "RIR" / "rir_target.wav", z["rir_target"][0, 0].astype(np.float32), int(z["fs"]),
                     subtype="FLOAT")
        (out / "_complete").write_text(str(len(ho)))
    t["target_S3S7"] = out
    for k, v in t.items():
        print(k, v, (v / "_complete").read_text())
    return t


if __name__ == "__main__":
    build()
