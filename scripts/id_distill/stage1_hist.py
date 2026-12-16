#!/usr/bin/env python3
"""ID-distill stage 1.5 item 5: histograms of every rule quantity against the corpus envelope (two small PNGs)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envelope import EXP  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "reports/id-distill/stage1"
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e7e7e7", "#c9c9c9"
COL = {"dEchorate": "#257de0", "BUT": "#f47230"}
# title, corpus key, candidate column, limits used by the rule, axis range
P = [("R1  room width x (m)", "room_x", "Lx", None, (0, 30)), ("R1  room depth y (m)", "room_y", "Ly", None, (0, 30)),
     ("R3  mic to wall y = 0 (m)", "mic_wall_y0", "mic_wall_y0", None, (0, 6)),
     ("R4  mic to nearer side wall (m)", "mic_side_wall", "mic_side_wall", "min", (0, 7.5)),
     ("R5  mic height (m)", "mic_z", "mic_z", None, (0, 6)), ("R6  source y - mic y (m)", "src_front", "src_front", (0, None), (-10, 15)),
     ("R7  source to nearest plan wall (m)", "src_wall_min", "src_wall_min", "min", (-.5, 7.5)),
     ("R8  source height (m)", "src_z", "src_z", None, (0, 4)), ("R9  |source elevation| (deg)", "elev_abs", "elev_abs", "max", (0, 90)),
     ("R10  horizontal distance (m)", "dist_h", "dist_h", None, (0, 18)), ("R11  room height (m)", "room_z", "Lz", (2.3, 6), (0, 15)),
     ("R12  RT60 (s)", "rt60", "RT60", (.12, 1.5), (0, 2))]


def fig(d, name, title):
    env = json.loads((EXP / "envelope.json").read_text())["envelope"]
    c = np.load(EXP / "corpus_train_geometry.npz")
    plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    f, ax = plt.subplots(3, 4, figsize=(12, 7.4))
    for a, (t, ck, col, lim, rg) in zip(ax.flat, P):
        e = env[ck]
        lo, hi = {"min": (e["min"], None), "max": (None, e["max"])}.get(lim, (e["min"], e["max"])) if not isinstance(lim, tuple) else lim
        b = np.linspace(*rg, 41)
        h = lambda x: np.histogram(np.clip(x, rg[0], rg[1]), b)[0] / len(x)  # noqa: E731
        a.axvspan(rg[0] if lo is None else lo, rg[1] if hi is None else hi, color="#f1f1f1", lw=0, zorder=0)
        a.stairs(h(c[ck]), b, fill=True, color=GRAY, zorder=1, label="corpus, training split (100 000)")
        for ds, k in COL.items():
            x = d[d.dataset == ds][col].values
            a.stairs(h(x), b, color=k, lw=2, zorder=2, label=f"{ds} ({len(x)} RIRs)")
        a.set_title(t, loc="left", fontsize=9, color=INK)
        a.set_xlim(*rg); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.spines["bottom"].set_color(GRID); a.tick_params(length=0)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    h_, l_ = ax.flat[0].get_legend_handles_labels()
    h_.append(plt.Rectangle((0, 0), 1, 1, color="#f1f1f1")); l_.append("range allowed by the rule")
    f.legend(h_, l_, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(.01, .955))
    f.suptitle(title + " Share of RIRs per bin; values beyond an axis are in its last bin.", x=.015, ha="left", fontsize=10)
    f.tight_layout(rect=(0, 0, 1, .92))
    f.savefig(OUT / name, dpi=110)


d = pd.read_csv(EXP / "candidates.csv")
OUT.mkdir(parents=True, exist_ok=True)
fig(d, "hist_candidates.png", "All candidates against the corpus.")
fig(d[d.ID == 1], "hist_id.png", "ID RIRs against the corpus.")
