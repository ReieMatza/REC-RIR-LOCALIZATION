#!/usr/bin/env python3
"""scripts/worker3_watchdog.py for the E1 queues: same log scan, chain check, idle-GPU check and STATUS lines, on the queue's logs.
Root: E1_WATCH_ROOT (default <EXP>/e1; stage 4b: <EXP>/e1-seeds, stage 5: <EXP>/e2); WATCHDOG_DIR = <root>/watchdog."""
import os
import sys
from pathlib import Path

R = Path(os.environ.get("E1_WATCH_ROOT", "/storage/reie/experiments/id-distill/e1"))
W = R / "watchdog"
W.mkdir(parents=True, exist_ok=True)
os.environ["WATCHDOG_DIR"] = str(W)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import worker3_watchdog as w  # noqa: E402

w.logs = lambda: [f for f in [W / "chain.log", *sorted(f for g in ("f*/[DL]*", "f*/s2*", "f*-s*", "*-f*-s*") for n in ("train", "eval") for f in R.glob(f"{g}/{n}.log"))] if f.exists()]
w.main()
