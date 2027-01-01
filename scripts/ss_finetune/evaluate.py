#!/usr/bin/env python3
"""F1 evaluation (plan reports/soundspaces/EXPERIMENTS_SS_FINETUNE.md), the same code for the locked model and both arms.

  run <model> <row> ...   rows: meas twin w1_s00 w1_s03 (685 A0/A1 ID RIRs, ss2.ROOT), std748 (all A0/A1 RIRs, standard protocol), synth (5 000 cached
                          C2 clips). dEchorate rows: scripts/eval_but.run through distill/big_eval.dech, 20 clips per RIR, SNR 20 dB, seed 42.
Models: locked = the locked best.tar; fmix, fctrl = the last step of the arm.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "soundspaces"))
import w  # noqa: E402  (adds the W1 rows to ss2.ROOT)

S = w.S
RUNS = Path("/storage/reie/experiments/ss-finetune")
OUT = RUNS / "eval"
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
CKPT = {"locked": LOCKED, "fmix": RUNS / "fmix/ckpt/last.tar", "fctrl": RUNS / "fctrl/ckpt/last.tar"}
ROOT = {**{r: S.ROOT[r] for r in ("meas", "twin", "w1_s00", "w1_s03")}, "std748": Path("/storage/reie/data/dechorate-arr01")}
NRIR = {"std748": 748}


def pipe_loader():
    """eval_but's DataLoader with arrays sent through pipes: same items, order and batches; /dev/shm is 64 MB here and several jobs share it."""
    import numpy as np
    import torch
    import scripts.eval_but as eb
    from torch.utils.data import DataLoader

    class Pipe(DataLoader):
        def __init__(self, *a, **k):
            super().__init__(*a, collate_fn=_np_collate, **{**k, "pin_memory": False})

        def __iter__(self):
            for b in super().__iter__():
                yield [torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in b]
    eb.DataLoader = Pipe


def _np_collate(batch):
    import numpy as np
    import torch
    out = []
    for c in zip(*batch):
        if torch.is_tensor(c[0]):
            out.append(np.stack([x.numpy() for x in c]))
        elif isinstance(c[0], (int, float, np.number)):
            out.append(np.array(c, dtype=np.float64 if isinstance(c[0], float) else None))
        else:
            out.append(list(c))
    return out


def run(model, rows):
    pipe_loader()
    from big_eval import dech
    from eval_distill import synth
    for r in rows:
        out = OUT / model / r; out.mkdir(parents=True, exist_ok=True)
        if r == "synth":
            (out / "synth.json").write_text(json.dumps(dict(synth("L", CKPT[model], "cuda:0", 5000), ckpt=str(CKPT[model]))))
        else:
            n = sum(1 for _ in ROOT[r].rglob("rotated_metadata.json")); assert n == NRIR.get(r, 685), (r, n)
            dech(CKPT[model], ROOT[r], out, "normal", "cuda:0")
        print("DONE", model, r, flush=True)


if __name__ == "__main__":
    run(sys.argv[2], sys.argv[3:])
