#!/usr/bin/env python3
"""Worker-3 watchdog for the GPU chain (R1 array-swap eval -> task-4 queues C6 -> R6 folds -> R6 extra eval).

Every 120 s:
  - scans the job logs for new failure lines (Traceback, CUDA OOM, BLOCKED, FAILED, non-finite, Killed, exit != 0);
  - checks the processes: R1 eval parts, chain, task-4 queue workers;
  - checks for idle GPUs while the chain is not done.
Each new problem becomes one line in events.log ("FAIL ..." / "WARN ..." / "FIXED ..." / "INFO ...") and, for FAIL and
FIXED, a "WATCHDOG:" line in reports/twin-adapt/STATUS.md pushed to twin-adapt.
Automatic handling (safe cases only):
  - an R1 eval part that died before "done" is restarted (it skips folds already written), at most 2 times;
  - a task-4 queue worker that died before "queue finished" while the chain still waits is restarted on the same GPU
    (its own claim lets it resume its run), at most 2 times per GPU; the chain waits for the restarted worker too.
Everything else (chain death, OOM, repeated failure) is reported for the worker to handle.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

W = Path(os.environ.get("WATCHDOG_DIR", "/storage/reie/experiments/worker3"))  # worker 4: WATCHDOG_DIR=.../worker4
REPO = Path("/storage/reie/REC-RIR-LOCALIZATION")
PY = "/storage/reie/.venv_custom_ssh/bin/python"
A = Path("/storage/reie/experiments/r1-dechorate-controls/round2/arrayswap")
LC = Path("/storage/reie/experiments/data-limit/lc")
TA = Path("/storage/reie/experiments/twin-adapt")
STATE = W / "watchdog_state.json"
EVENTS = W / "events.log"
PAT = re.compile(r"Traceback|CUDA out of memory|OutOfMemoryError|BLOCKED|FAILED|non-finite|Killed|Segmentation fault|"
                 r"=== .* exit [1-9]|RuntimeError|No space left")
sys.path.insert(0, str(REPO / "scripts/distill"))


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def event(kind, msg, st, status=True):
    with EVENTS.open("a") as f:
        f.write(f"{now()} {kind} {msg}\n")
    if status and kind in ("FAIL", "FIXED"):
        try:
            from eval_distill import git_push, status_line
            status_line(f"WATCHDOG {kind}: {msg}")
            git_push([REPO / "reports/twin-adapt/STATUS.md"], f"watchdog: {kind.lower()}")
        except Exception as e:  # never let reporting kill the watchdog
            with EVENTS.open("a") as f:
                f.write(f"{now()} WARN status push failed: {e!r}\n")


def logs():
    fs = [A / "part0.log", A / "part1.log", W / "chain.log", W / "queue6_gpu0.log", W / "queue6_gpu1.log", W / "r6.log",
          W / "r6_extra0.log", W / "r6_extra1.log", TA / "phase3-source-holdout-g0/run.log", TA / "phase3-source-holdout-g1/run.log"]
    sub = REPO / "reports/data-limit/subsets_f346.json"
    if sub.exists():
        for r in json.loads(sub.read_text())["runs"]:
            fs += [LC / r["name"] / "train.log", LC / r["name"] / "eval.log"]
    return [f for f in fs if f.exists()]


def scan(st):
    off = st.setdefault("offsets", {})
    for f in logs():
        k = str(f)
        size = f.stat().st_size
        start = off.get(k)
        if start is None:  # first sight: only lines written after the watchdog started count (R6 run.logs hold old crashes)
            start = size if f.name == "run.log" or (W.name != "worker3" and not st.get("first_scan_done")) else 0  # worker 4: logs older than the watchdog do not count
        if size < start:
            start = 0
        if size > start:
            with f.open("rb") as h:
                h.seek(start)
                new = h.read().decode(errors="replace").splitlines()
            hits = [l.strip() for l in new if PAT.search(l)]
            if hits:
                event("FAIL", f"{f}: {hits[0][:200]}" + (f" (+{len(hits) - 1} more matching lines)" if len(hits) > 1 else ""), st)
        off[k] = size
    st["first_scan_done"] = True


def restart_r1(st):
    if W.name != "worker3":  # R1 belonged to the worker-3 chain only
        return
    for i in (0, 1):
        log, pidf = A / f"part{i}.log", A / f"part{i}.pid"
        if not pidf.exists() or alive(pidf.read_text().strip()):
            continue
        txt = log.read_text(errors="replace") if log.exists() else ""
        if txt.rstrip().endswith("done"):
            continue
        n = st.setdefault("r1_restarts", {}).get(str(i), 0)
        if n >= 2:
            if not st.get(f"r1_gaveup_{i}"):
                event("FAIL", f"R1 array-swap part {i} died again after 2 restarts; left for the worker (see {log})", st)
                st[f"r1_gaveup_{i}"] = True
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(1 - i), PYTHONUNBUFFERED="1")
        p = subprocess.Popen([PY, "scripts/round2/r1_arrayswap.py", "--device", "cuda:0", "--part", f"{i}/2"], cwd=REPO, env=env,
                             stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        pidf.write_text(str(p.pid))
        st["r1_restarts"][str(i)] = n + 1
        event("FIXED", f"R1 array-swap part {i} had died before finishing; restarted (attempt {n + 1}, pid {p.pid}, skips folds already written)", st)


def restart_queues(st):
    pf = W / "queue6.pids"
    if not pf.exists() or (W / "chain.log").exists() and "task 4 queues exited" in (W / "chain.log").read_text():
        return
    pids = pf.read_text().split()
    cur = st.setdefault("queue_pids", {"0": pids[0], "1": pids[1] if len(pids) > 1 else ""})
    for g in ("0", "1"):
        if not cur[g] or alive(cur[g]):
            continue
        log = W / f"queue6_gpu{g}.log"
        if f"GPU {g}: queue finished" in (log.read_text(errors="replace") if log.exists() else ""):
            continue
        n = st.setdefault("q_restarts", {}).get(g, 0)
        if n >= 2:
            if not st.get(f"q_gaveup_{g}"):
                event("FAIL", f"task-4 queue on GPU {g} died again after 2 restarts; left for the worker (see {log})", st)
                st[f"q_gaveup_{g}"] = True
            continue
        p = subprocess.Popen([PY, "scripts/distill/dl_run.py", "queue", "--gpu", g, "--which", "C6"], cwd=REPO,
                             stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        cur[g] = str(p.pid)
        (W / f"queue6_gpu{g}.restarted_pid").write_text(str(p.pid))
        st["q_restarts"][g] = n + 1
        event("FIXED", f"task-4 queue on GPU {g} died before finishing; restarted (attempt {n + 1}, pid {p.pid}; resumes its claimed run)", st)


def check_chain(st):
    cl = (W / "chain.log").read_text() if (W / "chain.log").exists() else ""
    if "chain done" in cl:
        if not st.get("chain_done"):
            event("INFO", "chain done", st, status=False)
            st["chain_done"] = True
        return True
    pid = (W / "chain.pid").read_text().strip()
    if not alive(pid) and not st.get("chain_dead"):
        event("FAIL", "the GPU chain script died before 'chain done' (not restarted automatically: it could start duplicate "
              "trainings); left for the worker", st)
        st["chain_dead"] = True
    return False


def check_idle(st, done):
    if done:
        return
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=60).stdout.split()
        used = [int(x) for x in out]
    except Exception:
        return
    idle = [i for i, u in enumerate(used) if u < 500]
    c = st.setdefault("idle_count", {})
    for i in range(len(used)):
        c[str(i)] = c.get(str(i), 0) + 1 if i in idle else 0
        if c[str(i)] == 8:  # ~16 min idle (startup on the network filesystem can take ~10 min)
            event("WARN", f"GPU {i} idle for ~16 min while the chain is not done", st, status=False)


def main():
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    event("INFO", f"watchdog started (pid {os.getpid()})", st, status=False)
    while True:
        try:
            scan(st)
            restart_r1(st)
            restart_queues(st)
            done = check_chain(st)
            check_idle(st, done)
        except Exception as e:
            event("WARN", f"watchdog error {e!r}", st, status=False)
        STATE.write_text(json.dumps(st))
        if st.get("chain_done"):
            event("INFO", "watchdog exits (chain done)", st, status=False)
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
