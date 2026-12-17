#!/usr/bin/env python3
"""scripts/worker3_watchdog.py for the E1 queue: same log scan, chain check, idle-GPU check and STATUS lines, on E1's logs (WATCHDOG_DIR = <EXP>/e1/watchdog)."""
import os
import sys
from pathlib import Path

W = Path("/storage/reie/experiments/id-distill/e1/watchdog")
W.mkdir(parents=True, exist_ok=True)
os.environ["WATCHDOG_DIR"] = str(W)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import worker3_watchdog as w  # noqa: E402

w.logs = lambda: [f for f in [W / "chain.log", *sorted(W.parent.glob("f[1-6]/[DL]/train.log")), *sorted(W.parent.glob("f[1-6]/[DL]/eval.log"))] if f.exists()]
w.main()
