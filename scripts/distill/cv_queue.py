#!/usr/bin/env python3
"""Distill-CV queue worker (EXPERIMENTS_DISTILL_CV.md sections 3, 6, 7). One worker per GPU:
  python scripts/distill/cv_queue.py --gpu 0      (and --gpu 1)
Order: D and L for folds 1-6 (f1-D, f1-L, f2-D, ...), then DL for folds 1-6. A worker claims the next unclaimed run
(atomic mkdir of <run>/.claim), so the two GPUs never take the same run; on restart a worker first finishes the
runs it had claimed (training resumes from ckpt/latest.tar, evaluation from the partial results.json).
Per run:
  - W&B: scripts/distill/wandb_sync.py follows the run (project rec-rir-localization, group distill-cv, name
    cv-f<k>-<arm>; config = run_info.json incl. the fold description). W&B down -> training goes on; back-fill later.
  - training: train_distill.py --arm A --pairs <fold pairs> --heldout Sa Sb --steps 5000 --ckpt-every 2500
  - evaluation (in the background, on the same GPU, while the next run trains; at most one at a time per GPU):
    cv_eval at step 2500 and step 5000, then a STATUS.md line, cv_tables update (interim.md, W&B tables), push.
A blocked run (training failed) is recorded in STATUS.md and skipped; the worker retries skipped runs at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT  # noqa: E402
from cv_data import EXP, load_folds  # noqa: E402

PY = "/storage/reie/.venv_custom_ssh/bin/python"
STEPS, CKPT_EVERY = 5000, 2500
KEYFILE = Path("/storage/reie/.WANDB_KEY")


def run_list():
    ks = [f["fold"] for f in load_folds()]
    return [(k, arm) for k in ks for arm in ("D", "L")] + [(k, "DL") for k in ks]


def env_for(gpu):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_SILENT="true")
    if KEYFILE.exists():
        for line in KEYFILE.read_text().splitlines():
            if line.startswith("WANDB_API_KEY="):
                e["WANDB_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    return e


def claim(rd: Path, gpu: int) -> bool:
    rd.mkdir(parents=True, exist_ok=True)
    c = rd / ".claim"
    try:
        os.mkdir(c)
        (c / "gpu").write_text(str(gpu))
        return True
    except FileExistsError:
        return (c / "gpu").exists() and (c / "gpu").read_text().strip() == str(gpu)  # my own claim (restart)


def evaluated(rd: Path) -> bool:
    return all((rd / "evals" / f"step{s}" / "results.json").exists() and
               "synth_1000" in json.loads((rd / "evals" / f"step{s}" / "results.json").read_text())
               for s in range(CKPT_EVERY, STEPS + 1, CKPT_EVERY))


def start_sync(k, arm, rd, env):
    log = open(rd / "wandb_sync.log", "a")
    return subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(rd), "--name", f"cv-f{k}-{arm}",
                             "--group", "distill-cv", "--step0", str(EXP / f"f{k}" / "step0" / "results.json"),
                             "--follow", "--tags", "distill", "distill-cv", f"fold-{k}", f"arm-{arm}",
                             "--notes", f"Distill-CV fold {k}, arm {arm}. Plan: reports/distill-cv/EXPERIMENTS_DISTILL_CV.md"],
                            cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)


def train(k, arm, rd, env, fold):
    if (rd / "DONE").exists():
        return True
    info = {"distill_cv": True, "fold": k, "heldout_sources": fold["heldout"], "train_sources": fold["train"],
            "filtered_train_pairs": fold.get("train_pairs"), "judged_step": STEPS, "wandb_group": "distill-cv"}
    (rd / "fold_info.json").write_text(json.dumps(info, indent=1))
    cmd = [PY, "scripts/distill/train_distill.py", "--arm", arm, "--pairs", str(EXP / f"f{k}" / "pairs_train.csv"),
           "--heldout", *fold["heldout"], "--steps", str(STEPS), "--ckpt-every", str(CKPT_EVERY),
           "--extra-info", str(rd / "fold_info.json"), "--out", str(rd), "--device", "cuda:0"]
    if (rd / "ckpt" / "latest.tar").exists():
        cmd.append("--resume")
    with open(rd / "train.log", "a") as log:
        r = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return r.returncode == 0 and (rd / "DONE").exists()


def eval_and_report(k, arm, rd, gpu):
    """Runs in a child process: evaluate both checkpoints, then STATUS line, tables, push."""
    code = f"""
import sys, json
sys.path.insert(0, 'scripts/distill')
from pathlib import Path
from cv_eval import evaluate
from eval_distill import status_line, git_push
from cv_tables import update, REPORT
from common import PROJECT
rd = Path({str(rd)!r})
for s in range({CKPT_EVERY}, {STEPS} + 1, {CKPT_EVERY}):
    r = evaluate({k}, {arm!r}, rd / 'ckpt' / f'step{{s}}.tar', rd / 'evals' / f'step{{s}}', 'cuda:0')
h = r['heldout']
txt = (f"Distill-CV f{k} {arm} (held out {{'+'.join(r['heldout_sources'])}}) step {STEPS}: "
       + "; ".join(f"{{u}} order {{h[u]['pair_order_acc']:.2f}} r {{h[u]['within_mic_r']:+.2f}} raw {{h[u]['raw_mae_deg']:.1f}}"
                   for u in ('A0', 'A1', 'pooled'))
       + f"; memo raw {{r['train_memo']['pooled']['raw_mae_deg']:.1f}}; synthetic guard {{r['synth_1000']['angle_mae_deg']:.2f}} deg.")
status_line(txt)
update()
git_push([PROJECT / 'reports/twin-adapt/STATUS.md', REPORT / 'interim.md', REPORT / 'unit_table.csv', REPORT / 'analysis.json'],
         'distill-cv: f{k} {arm} evaluated')
print('evaluated and reported', flush=True)
"""
    log = open(rd / "eval.log", "a")
    return subprocess.Popen([PY, "-c", code], cwd=PROJECT, env=env_for(gpu), stdout=log, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_distill import git_push, status_line
    env = env_for(a.gpu)
    folds = {f["fold"]: f for f in load_folds()}
    ev = None  # running evaluation process on this GPU
    skipped = []
    for attempt in range(2):
        todo = run_list() if attempt == 0 else skipped
        skipped = []
        for k, arm in todo:
            rd = EXP / f"f{k}" / arm
            if not claim(rd, a.gpu):
                continue
            if (rd / "DONE").exists() and evaluated(rd):
                continue
            sync = start_sync(k, arm, rd, env)
            ok = train(k, arm, rd, env, folds[k])
            if not ok:
                status_line(f"Distill-CV f{k} {arm}: training BLOCKED on GPU {a.gpu} (see {rd}/train.log); skipped, retried at the end.")
                git_push([PROJECT / "reports/twin-adapt/STATUS.md"], f"distill-cv: f{k} {arm} blocked")
                sync.terminate()
                skipped.append((k, arm))
                continue
            if ev is not None:
                ev.wait()  # at most one evaluation per GPU
            ev = eval_and_report(k, arm, rd, a.gpu)
            print(f"GPU {a.gpu}: f{k} {arm} trained; evaluation started", flush=True)
    if ev is not None:
        ev.wait()
    print(f"GPU {a.gpu}: queue finished; skipped {skipped}", flush=True)


if __name__ == "__main__":
    main()
