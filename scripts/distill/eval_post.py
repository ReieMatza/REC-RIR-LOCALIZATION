#!/usr/bin/env python3
"""Evaluate one pilot checkpoint (eval_distill.evaluate) and post it like the watcher: summary json in
reports/distill/evals/, a STATUS.md line, push. Used to split an arm's remaining checkpoints over both GPUs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_distill import EXP, REPORT_EVALS, STATUS, evaluate, fmt_line, git_push, status_line, summary  # noqa

arm, step, dev = sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "cuda:0"
run = EXP / arm
ck = run / "ckpt" / f"step{step}.tar"
res = evaluate(arm, ck, run / "evals" / f"step{step}", dev, full=(step == 20000))
s = summary(res)
locked = json.loads((EXP / "step0" / "results.json").read_text())["E6_synth_1000"]["angle_mae_deg"]
jp = REPORT_EVALS / f"{arm}_step{step}.json"
jp.write_text(json.dumps({"arm": arm, "step": step, "ckpt": str(ck), **s}, indent=1, default=float))
status_line(fmt_line(arm, step, s, locked))
git_push([STATUS, jp], f"distill: {arm} step {step} evaluated")
print("evaluated", ck, flush=True)
