#!/usr/bin/env python3
"""SS2: does the locked model fail on SoundSpaces twins as on the measured RIRs? (evaluation only, project venv)

  run <row> ...   scripts/eval_but.run through distill/big_eval.dech: 685 RIRs x 20 clips, SNR 20 dB, seed 42; every row lists the same RIRs in the
                  same order, so all rows get the same speech and noise. Rows: twin (HT twins), meas (measured, clamped metadata), s00 s01 s03 s06, and the
                  descriptive extras <set>_nocal (engine's own reflection level).
  report          reports/soundspaces/SS2/tables.md, metrics.json: main table, reading, cells, signal check

Coded before any result:
  - reading as in the plan, on raw (clip-level mean): f(c) = (S - T) / (M - T); only the calibrated sets count;
  - "units correct": E1's 12 units (fold x array, both held-out sources ordered correctly at the majority of the microphone positions), because a single
    array x source cell has no order to judge; the array x source cells of stage 1b are given as raw errors;
  - "closest to measured" in the signal check: smallest mean absolute difference (dB) over the four medians (0-5, 5-50 ms; full band, above 4 kHz).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", REPO / "scripts/id_distill", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
DATA, EXP = Path("/storage/reie/data/soundspaces"), Path("/storage/reie/experiments/id-distill")
OUT = Path("/storage/reie/experiments/soundspaces/ss2")
REP = REPO / "reports/soundspaces/SS2"
SETS = {"s00": 0., "s01": .1, "s03": .3, "s06": .6}
ROOT = {"twin": EXP / "stage1b/twins/HT", "meas": EXP / "stage1c/meas_clamped", **{s + t: DATA / (s + t) for s in SETS for t in ("", "_nocal")}}
LABEL = {"twin": "HT twin (image source)", "meas": "measured (clamped metadata)", "s00": "SoundSpaces, scattering 0 (control)", "s01": "SoundSpaces, scattering 0.1",
         "s03": "SoundSpaces, scattering 0.3", "s06": "SoundSpaces, scattering 0.6"}
LABEL.update({s + "_nocal": LABEL[s] + ", engine's own reflection level" for s in SETS})
MAIN = ("twin", *SETS, "meas")


def run(rows):
    from big_eval import dech
    from zeroshot import LOCKED
    for r in rows:
        n = sum(1 for _ in ROOT[r].rglob("rotated_metadata.json")); assert n == 685, (r, n)
        dech(LOCKED, ROOT[r], OUT / r, "normal", "cuda:0"); print("DONE", r, flush=True)


def load(r):
    import zeroshot as z
    s = z.selected(); s = s[s.dataset == "dEchorate"]
    key = {str(w): q for q in s.rel for w in (ROOT[r] / q / "RIR").resolve().glob("*.wav")}
    d = pd.read_csv(OUT / r / "per_entry_preds.csv"); d["rel"] = d.rir_path.map(key)
    d = d.merge(s[["rel", "room", "array", "mic", "source", "angle"]], on="rel", suffixes=("_ev", ""))
    n = d.groupby("rel").size(); assert len(n) == 685 and (n == 20).all() and (d.gt_angle_deg - d.angle).abs().max() <= 1
    return d


def units(r):
    from cv_eval import unit_metrics
    from e1 import UNITS, folds, heldout_preds
    return sum(bool(m[u]["unit_correct"]) for f in folds() for m in [unit_metrics(heldout_preds(OUT / r / "per_entry_preds.csv", f))] for u in UNITS)


def signal():
    """Median over RIRs of the energy after the direct sound re the direct sound (dB). Direct sample: the stored pairs' measured / twin peak."""
    import soundfile as sf
    from control import early
    ix = pd.read_csv("/storage/reie/data/id-distill-pairs/dechorate-HT/index.csv").set_index("rel"); g = pd.read_csv(DATA / "geometry.csv").set_index("rel")
    res, cache = {}, OUT / "signal.json"
    if cache.exists():
        return {k: np.array(v) for k, v in json.loads(cache.read_text()).items()}
    for r, root in ROOT.items():
        rows = []
        for q in g.index:
            h, fs = sf.read(next((root / q / "RIR").glob("*.wav"))); assert fs == 16000 and h.ndim == 1
            t = float(ix.p_meas[q]) if r == "meas" else float(np.linalg.norm(g.loc[q, ["sx", "sy", "sz"]].to_numpy(float) - g.loc[q, ["mx", "my", "mz"]].to_numpy(float)) / 343 * fs)
            rows.append((*early(h, t), *early(h, t, True)))
        res[r] = np.median(np.array(rows), 0)
    cache.write_text(json.dumps({k: list(map(float, v)) for k, v in res.items()}))
    return res


def report():
    from zeroshot import block
    REP.mkdir(parents=True, exist_ok=True)
    rows = [r for r in ROOT if (OUT / r / "per_entry_preds.csv").exists()]
    P = {r: load(r) for r in rows}
    B = {r: block(d) for r, d in P.items()}; U = {r: units(r) for r in rows}
    raw, edge = {r: B[r]["raw_mae_deg"] for r in rows}, {r: B[r]["edge_fraction"] for r in rows}
    T, M = raw["twin"], raw["meas"]
    f = {r: (raw[r] - T) / (M - T) for r in rows}
    ctl = abs(raw["s00"] - T) <= 5 and abs(edge["s00"] - edge["twin"]) <= .1
    sc = [r for r in SETS if SETS[r] > 0]
    best = max(f[r] for r in sc)
    reading = "REPRODUCES" if any(f[r] >= .6 and edge[r] >= .4 for r in sc) else "PARTIAL" if best >= .3 else "DOES NOT REPRODUCE"
    o = [f"READING: {reading}; control {'OK' if ctl else 'OFF'} (|S(0) - T| = {abs(raw['s00'] - T):.1f}°, edge difference {abs(edge['s00'] - edge['twin']):.2f}); best f = {best:.2f}\n",
         "| RIRs | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | units correct (of 12) | f(c) |", "|" + "---|" * 8]
    for r in [*MAIN, *[q for q in rows if q.endswith("_nocal")]]:
        b = B[r]; o.append(f"| {LABEL[r]} | {b['raw_mae_deg']:.1f} | {b['fold_mae_deg']:.1f} | {b['dist_mae_m']:.2f} | {b['edge_fraction']:.2f} | {b['within_mic_r']:+.2f} | {U[r]} | {f'{f[r]:+.2f}' if r in SETS or r.endswith('_nocal') else '–'} |")
    big = max(sc, key=lambda r: abs(raw[r] - T))
    cell = {r: d.assign(e=(d.pred_angle_deg - d.gt_angle_deg).abs()).groupby(["array", "source"]).e.mean() for r, d in P.items()}
    ed = {r: {c: block(v)["edge_fraction"] for c, v in d.groupby(["array", "source"])} for r, d in P.items() if r in ("twin", "meas", big)}
    toward = {}
    o += ["", f"Raw error (°) per array × source; f and edge fraction for the setting with the largest change ({LABEL[big]}).\n",
          "| cell | HT twin | " + " | ".join(f"c = {SETS[r]:g}" for r in SETS) + " | measured | f, largest | edge twin / largest / measured | toward measured |", "|" + "---|" * 10]
    for c in cell["twin"].index:
        t, m, s = cell["twin"][c], cell["meas"][c], cell[big][c]
        toward[" ".join(c)] = bool((s - t) * (m - t) > 0)
        o.append(f"| {' '.join(c)} | {t:.1f} | " + " | ".join(f"{cell[r][c]:.1f}" for r in SETS) + f" | {m:.1f} | {(s - t) / (m - t):+.2f} | {ed['twin'][c]:.2f} / {ed[big][c]:.2f} / {ed['meas'][c]:.2f} | {'yes' if toward[' '.join(c)] else 'no'} |")
    S = signal(); near = {r: float(np.abs(S[r] - S["meas"]).mean()) for r in SETS}
    o += ["", "Energy after the direct sound relative to it (dB), median over the 685 RIRs.\n", "| RIRs | 0–5 ms | 5–50 ms | 0–5 ms, > 4 kHz | 5–50 ms, > 4 kHz | mean abs. difference from measured (dB) |", "|" + "---|" * 6]
    o += [f"| {LABEL[r]} | " + " | ".join(f"{x:+.1f}" for x in S[r]) + f" | {np.abs(S[r] - S['meas']).mean():.1f} |" for r in [*MAIN, *[s + '_nocal' for s in SETS]]]
    o.append(f"\nClosest to measured among the four settings: {LABEL[min(near, key=near.get)]}.")
    (REP / "tables.md").write_text("\n".join(o) + "\n")
    (REP / "metrics.json").write_text(json.dumps(dict(reading=reading, control_ok=ctl, f=f, blocks=B, units=U, toward=toward, signal={k: list(v) for k, v in S.items()}), indent=1, default=float))
    print("\n".join(o))


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else report()
