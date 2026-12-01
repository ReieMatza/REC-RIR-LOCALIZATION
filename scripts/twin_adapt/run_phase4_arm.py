#!/usr/bin/env python3
"""Twin-adapt phase 4 driver for one arm on one GPU.

Training runs in 2-epoch chunks (train.py with config epochs = current target, resumed from latest.tar; the
cosine schedule spans all 30 epochs), because training (36.6 GB) and evaluation do not fit on one GPU together.
After each chunk the new checkpoint is evaluated (section 4.4) and an update block is appended to
reports/phase4_arm<X>.md and STATUS.md, copied to the repo and pushed.

Selection metric (4.3): held-out twin-target loss; arm A: BUT room L212 (pairs passing the 2 ms rule);
arm B: held-out sources S3 + S7 on dechorate-arrX only. Early stop: no improvement over 3 consecutive
evaluations, or synthetic guard > locked + 2 deg at 2 consecutive evaluations.
dEchorate A0/A1 at each evaluation (reported, never used for selection): arm A all sources (normal),
arm B held-out sources S3 + S7 (normal); permuted metadata is run for the selected checkpoint in phase 5.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import toml

REPO = Path("/storage/reie/REC-RIR-LOCALIZATION")
PY = "/storage/reie/.venv_custom_ssh/bin/python"
TR = "/storage/reie/.venv_custom_ssh/bin/torchrun"
EXP = Path("/storage/reie/experiments/twin-adapt")
LOCKED = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
LOCKED_SYNTH_1000 = 19.263  # locked model, same 1000 synthetic clips (pilot-step0/evals/synth_guard_1000.json)
sys.path.insert(0, str(REPO))


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def status(msg):
    p = EXP / "STATUS.md"
    lines = p.read_text().split("\n")
    p.write_text("\n".join(lines[:2] + [f"- {now()} {msg}"] + lines[2:]))


def publish(files):
    dst = REPO / "reports/twin-adapt"
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        subprocess.run(["cp", str(f), str(dst / Path(f).name)], check=True)
    subprocess.run(["git", "-C", str(REPO), "add", "reports/twin-adapt"], check=True)
    subprocess.run(["git", "-C", str(REPO), "commit", "-q", "-m",
                    "twin-adapt: phase 4 update\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"])
    helper = "!f(){ GH_CONFIG_DIR=/storage/reie/.gh-config /storage/reie/.tools/gh auth git-credential \"$@\"; }; f"
    for _ in range(4):
        r = subprocess.run(["git", "-C", str(REPO), "-c", "credential.helper=", "-c", f"credential.helper={helper}",
                            "push", "origin", "twin-adapt"], capture_output=True)
        if r.returncode == 0:
            break


def ev(cmd_args, gpu, log):
    env = {"CUDA_VISIBLE_DEVICES": str(gpu)}
    with open(log, "a") as fh:
        subprocess.run([PY, "scripts/twin_adapt/eval_ckpt.py", *cmd_args, "--device", "cuda:0"],
                       cwd=REPO, env={**__import__("os").environ, **env}, stdout=fh, stderr=subprocess.STDOUT, check=True)


def evaluate(arm, ck, out, gpu):
    out.mkdir(parents=True, exist_ok=True)
    log = out / "eval.log"
    sel = ["--trees", "but-all", "--rooms", "VUT_FIT_L212"] if arm == "A" else ["--trees", "dechorate-arrX"]
    ev(["heldout-loss", "--ckpt", str(ck), "--out", str(out), *sel], gpu, log)
    ev(["synth-guard", "--ckpt", str(ck), "--out", str(out)], gpu, log)
    subset = "all" if arm == "A" else "heldout"
    ev(["dechorate", "--subset", subset, "--film-modes", "normal", "--ckpt", str(ck), "--out", str(out)], gpu, log)
    r = {"sel": json.loads((out / "heldout_loss.json").read_text())["heldout_twin_loss"],
         "synth": json.loads((out / "synth_guard_1000.json").read_text())}
    m = json.loads((out / f"dechorate_{subset}_metrics.json").read_text())
    keys = ["overall", "without_S8"] if arm == "A" else ["heldout_S3_S7"]
    r["dech"] = {k: m[k] for k in keys}
    return r


def fmt_block(arm, epoch, r, r0):
    lines = [f"\n### Arm {arm}, epoch {epoch} ({epoch * 5000} optimizer steps) — {now()}\n",
             f"- selection metric (held-out twin-target loss, {'BUT L212' if arm == 'A' else 'S3+S7 on A2-A5'}): "
             f"**{r['sel']:.4f}** (step 0: {r0['sel']:.4f})",
             f"- synthetic guard (1000 clips): {r['synth']['angle_mae_deg']:.2f} deg / {r['synth']['distance_mae_m']:.3f} m "
             f"(locked: {LOCKED_SYNTH_1000:.2f} deg / 0.259 m; limit {LOCKED_SYNTH_1000 + 2:.2f} deg)",
             "", "| dEchorate A0/A1 | raw clip | raw RIR-median | folded clip | distance clip | edge | step-0 raw clip | step-0 edge |",
             "|---|---|---|---|---|---|---|---|"]
    for k, b in r["dech"].items():
        b0 = r0["dech"][k]
        lines.append(f"| {k} | {b['raw_mae_deg']:.2f} | {b['raw_mae_deg_rir_median']:.2f} | {b['fold_mae_deg']:.2f} | "
                     f"{b['dist_mae_m']:.3f} | {b['edge_fraction']:.2f} | {b0['raw_mae_deg']:.2f} | {b0['edge_fraction']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B"])
    ap.add_argument("--gpu", required=True)
    a = ap.parse_args()
    arm, gpu = a.arm, a.gpu
    run = EXP / f"phase4-arm{arm}"
    run.mkdir(parents=True, exist_ok=True)
    report = EXP / "reports" / f"phase4_arm{arm}.md"
    base_cfg = REPO / f"config/twin-adapt/phase4-{arm}-1gpu.toml"
    cfg = toml.load(base_cfg)
    max_ep, every = cfg["trainer"]["train"]["epochs"], cfg["trainer"]["validation"]["interval"]

    if not report.exists():
        hdr = (f"# Phase 4 — arm {arm}\n\n"
               + ("**Exploratory arm** (author decision): BUT twins are verified only for the direct path "
                  "(alignment within 2 ms); the BUT echo check was not informative.\n\n" if arm == "A" else "")
               + f"Training: per-GPU batch 2 x 2-step accumulation (effective 4), lr 1e-4 cosine to 1e-6 over "
                 f"{max_ep} epochs, epoch = 20 000 samples, evaluation every {every} epochs. Config `{base_cfg.relative_to(REPO)}`.\n")
        report.write_text(hdr)
    r0 = evaluate(arm, LOCKED, run / "evals/step0", gpu)
    report.write_text(report.read_text() + fmt_block(arm, 0, r0, r0))
    status(f"Phase 4 arm {arm}: started on GPU{gpu}; step-0 selection metric {r0['sel']:.4f}.")
    publish([report, EXP / "STATUS.md"])

    hist, epoch, stop = [], 0, ""
    while epoch < max_ep:
        target = epoch + every
        c = toml.load(base_cfg)
        c["trainer"]["train"]["epochs"] = target
        chunk_cfg = run / f"chunk_epochs{target}.toml"
        chunk_cfg.write_text(toml.dumps(c))
        cmd = [TR, "--standalone", "--nnodes=1", "--nproc_per_node=1", "train.py", "-c", str(chunk_cfg), "-p", str(run)]
        cmd += ["-r"] if epoch > 0 else ["-s", str(LOCKED)]
        with open(run / "train.log", "a") as fh:
            rc = subprocess.run(cmd, cwd=REPO, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        ck = run / "ckpt" / f"epoch{target}.tar"
        if rc != 0 or not ck.exists():
            stop = f"training failed at epoch {target} (exit {rc})"
            break
        epoch = target
        r = evaluate(arm, ck, run / f"evals/epoch{epoch}", gpu)
        hist.append({"epoch": epoch, **r})
        report.write_text(report.read_text() + fmt_block(arm, epoch, r, r0))
        best = min(hist, key=lambda h: h["sel"])
        status(f"Phase 4 arm {arm}: epoch {epoch} evaluated: selection {r['sel']:.4f} (best {best['sel']:.4f} @ "
               f"epoch {best['epoch']}), synth {r['synth']['angle_mae_deg']:.2f} deg.")
        (run / "history.json").write_text(json.dumps(hist, indent=2))
        publish([report, EXP / "STATUS.md"])
        if len(hist) > 3 and min(h["sel"] for h in hist[-3:]) >= min(h["sel"] for h in hist[:-3]):
            stop = "early stop: no improvement of the selection metric over 3 consecutive evaluations"
            break
        g = [h["synth"]["angle_mae_deg"] > LOCKED_SYNTH_1000 + 2 for h in hist[-2:]]
        if len(g) == 2 and all(g):
            stop = "early stop: synthetic guard exceeded by > 2 deg at 2 consecutive evaluations"
            break
    stop = stop or f"reached {max_ep} epochs"
    best = min(hist, key=lambda h: h["sel"]) if hist else None
    msg = (f"Phase 4 arm {arm}: stopped ({stop}). Selected checkpoint: "
           + (f"epoch{best['epoch']} (selection {best['sel']:.4f})." if best else "none."))
    report.write_text(report.read_text() + f"\n**{msg}**\n")
    (run / "selected.json").write_text(json.dumps({"stop": stop, "best": best}, indent=2))
    status(msg)
    publish([report, EXP / "STATUS.md"])


if __name__ == "__main__":
    main()
