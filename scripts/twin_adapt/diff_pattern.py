#!/usr/bin/env python3
"""Twin-adapt phase 1.2: T0.3(b) difference pattern (octave band x time window, measured minus twin, median dB).

Uses T0's ``band_window_energy_frac`` unchanged, on the aligned pair files (measured ``rir`` and aligned twin
``rir_target`` share the direct-peak index). Computes BUT (rooms given) and dEchorate A0/A1 with the same code so
the two tables are comparable; T0's own dEchorate table is printed next to them for reference.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

T0 = Path("/storage/reie/experiments/retrain-realism-t0/run_t0_early_response.py")
PAIRS = Path("/storage/reie/data/twin-adapt-pairs")
OUT = Path("/storage/reie/experiments/twin-adapt/phase1/diff_pattern")


def load_t0():
    spec = importlib.util.spec_from_file_location("t0", T0)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def table_for(tree: str, rooms=None):
    t0 = load_t0()
    idx = pd.read_csv(PAIRS / tree / "index.csv")
    idx = idx[~idx.excluded]
    if rooms:
        idx = idx[idx.room.isin(rooms)]
    rows = []
    for p in idx.twin_path:
        d = np.load(p)
        m, t = d["rir"].ravel().astype(np.float64), d["rir_target"].ravel().astype(np.float64)
        peak = int(np.argmax(np.abs(t)))  # aligned: twin direct peak == measured direct peak index
        em, et = t0.band_window_energy_frac(m, 16000, peak), t0.band_window_energy_frac(t, 16000, peak)
        rows.append({f"diff_{k}": 10 * np.log10(max(em[k], 1e-20) / max(et[k], 1e-20)) for k in em})
    tab = t0.summarize_band_diffs(rows)
    return tab, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--but-rooms", nargs="*", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    but, n_but = table_for("but-all", a.but_rooms)
    dech, n_de = table_for("dechorate-arr01")
    ref = pd.read_csv("/storage/reie/experiments/retrain-realism-t0/early_response/t0_3b_band_window_meas_minus_twin_db.csv")
    merged = (but[["band", "window", "median_db"]].rename(columns={"median_db": "BUT_median_db"})
              .merge(dech[["band", "window", "median_db"]].rename(columns={"median_db": "dEchorate_A01_median_db"}))
              .merge(ref[["band", "window", "median_db"]].rename(columns={"median_db": "T0_dEchorate_median_db"})))
    merged.to_csv(OUT / "diff_pattern_but_vs_dechorate.csv", index=False)
    pivot = lambda col: merged.pivot(index="band", columns="window", values=col)
    corr = float(np.corrcoef(merged.BUT_median_db, merged.dEchorate_A01_median_db)[0, 1])
    summ = {"n_but_pairs": n_but, "n_dechorate_pairs": n_de, "but_rooms": a.but_rooms,
            "pearson_r_cells_BUT_vs_dEchorate": corr,
            "mean_abs_cell_diff_db": float((merged.BUT_median_db - merged.dEchorate_A01_median_db).abs().mean())}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    for col in ("BUT_median_db", "dEchorate_A01_median_db", "T0_dEchorate_median_db"):
        print(f"\n{col}\n" + pivot(col).to_string(float_format=lambda v: f"{v:+.1f}"))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
