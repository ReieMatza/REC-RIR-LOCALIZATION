#!/usr/bin/env python3
"""F1 driver, detached: per GPU wait for the locked model's evaluation (pid), train the arm, then both GPUs empty one queue of evaluation rows, then the
tables. Every arm end and every failure gives a STATUS line (pushed). A failed arm is not restarted here; an evaluation row is retried once.
  drive.py S pid_gpu0 pid_gpu1"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]; RUNS = Path("/storage/reie/experiments/ss-finetune"); PY = sys.executable
sys.path.insert(0, str(REPO / "scripts/distill"))
from eval_distill import STATUS, git_push, status_line  # noqa: E402
KEY = next(l.split("=", 1)[1].strip().strip("\"'") for l in open("/storage/reie/.WANDB_KEY") if l.startswith("WANDB_API_KEY="))
lock, done, failed = threading.Lock(), set(), set()
ROWS = ("meas", "std748", "twin", "w1_s00", "w1_s03", "synth")
jobs = [("locked", "std748")] + [(m, r) for r in ROWS for m in ("fmix", "fctrl")]


def say(t):
    with lock:
        status_line(t); git_push([STATUS], "QUEUE 34: status")


def sh(cmd, log, gpu):
    with open(log, "a") as f:
        return subprocess.run([PY, *map(str, cmd)], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "WANDB_API_KEY": KEY}).returncode


def have(m, r):
    return (RUNS / "eval" / m / r / ("synth.json" if r == "synth" else "per_entry_preds.csv")).is_file()


def gpu(g, arm, S, pid):
    while Path(f"/proc/{pid}").exists():
        time.sleep(5)
    t = time.time(); rc = sh(["scripts/ss_finetune/train.py", "--arm", arm, "--steps", S, "--out", RUNS / arm], RUNS / f"logs/train_{arm}.log", g)
    ok = rc == 0 and (RUNS / arm / "DONE").exists()
    (done if ok else failed).add(arm)
    say(f"QUEUE 34: {arm} finished, {S} steps in {(time.time() - t) / 3600:.2f} h; evaluation next." if ok else f"WATCHDOG FAIL: {arm} training stopped with exit {rc} after {(time.time() - t) / 3600:.2f} h (logs/train_{arm}.log); needs the worker.")
    while True:
        with lock:
            j = next((j for j in jobs if j[0] == "locked" or j[0] in done), None)
            if j:
                jobs.remove(j)
        if j is None:
            if not jobs or all(m in failed for m, _ in jobs):
                return
            time.sleep(20); continue
        for _ in range(2):
            if not have(*j):
                sh(["scripts/ss_finetune/evaluate.py", "run", *j], RUNS / f"logs/eval_{j[0]}_{j[1]}.log", g)
        if not have(*j):
            say(f"WATCHDOG FAIL: evaluation {j[0]} {j[1]} failed twice (logs/eval_{j[0]}_{j[1]}.log).")


if __name__ == "__main__":
    S = sys.argv[1]; th = [threading.Thread(target=gpu, args=(g, a, S, p)) for g, a, p in ((0, "fmix", sys.argv[2]), (1, "fctrl", sys.argv[3]))]
    [t.start() for t in th]; [t.join() for t in th]
    for r in ("meas", "twin", "w1_s00", "w1_s03"):
        if not have("locked", r):
            sh(["scripts/ss_finetune/evaluate.py", "run", "locked", r], RUNS / f"logs/eval_locked_{r}.log", 0)
    if not failed:
        rc = sh(["scripts/ss_finetune/report.py"], RUNS / "logs/report.log", 0); print("report exit", rc, flush=True)
    print("DRIVER DONE", sorted(done), "failed", sorted(failed), flush=True)
