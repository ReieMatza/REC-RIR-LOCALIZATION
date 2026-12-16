#!/usr/bin/env python3
"""Insert one line at the top of STATUS (newest first): status.py "text" """
import sys
from datetime import datetime, timezone
from pathlib import Path
p = Path(__file__).resolve().parents[2] / "reports/twin-adapt/STATUS.md"
L = p.read_text().split("\n")
i = next(k for k, l in enumerate(L) if l.startswith("- "))
L.insert(i, f"- {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ} {sys.argv[1]}")
p.write_text("\n".join(L))
