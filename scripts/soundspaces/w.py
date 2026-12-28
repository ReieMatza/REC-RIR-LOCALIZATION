#!/usr/bin/env python3
"""W1 and W2 (amendment 2026-12-28 evening): evaluation, signal check, readings (project venv; same code, clips and metadata as SS2).

  run <row> ...   locked model on w2_rebuild w2_v1..v4 w1_s00 w1_s03. The HT twin, measured and SS2 rows are the SS2 predictions: same evaluation code and
                  seed, same RIR order; SS2 showed that a rerun reproduces them.
  signal          <OUT>/w_signal.json: energies 0-5 and 5-50 ms re the direct sound (as SS2), and re the rebuild for the 0.5 dB check
  report          reports/soundspaces/W/{tables.md,metrics.json}

Readings coded before any result, on the clip-level raw error:
  W1  g = (68.3 - S_new) / (68.3 - T): >= 0.6 explains, <= 0.2 does not explain, else partial.
  W2  control |R - T| <= 5; f = (S_v - R) / (M - R): any >= 0.5 waveform-sensitive, all < 0.2 insensitive, else partial.
  0.5 dB check: difference of the medians over RIRs, in each of the four measures, V1, V2, V4 against the rebuild. The levels are relative to the direct sound, which the
  variants do not change.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ss2 as S  # noqa: E402

REP = S.REPO / "reports/soundspaces/W"
V2 = {"w2_rebuild": "rebuild", "w2_v1": "V1, random sign", "w2_v2": "V2, noise burst", "w2_v3": "V3, phase scramble", "w2_v4": "V4, random sign, first 5 ms"}
W1 = {"w1_s00": "RT60-matched, scattering 0", "w1_s03": "RT60-matched, scattering 0.3"}
S.ROOT.update({k: S.DATA / k for k in (*V2, *W1)}); S.LABEL.update(V2); S.LABEL.update(W1)
S.LABEL.update(s00="SS2, scattering 0", s03="SS2, scattering 0.3")
MEAS = ("0–5 ms", "5–50 ms", "0–5 ms, > 4 kHz", "5–50 ms, > 4 kHz")


def signal(rows):
    import soundfile as sf
    from rirstats import early
    f = S.OUT / "w_signal.json"; res = json.loads(f.read_text()) if f.exists() else {}
    g = pd.read_csv(S.DATA / "geometry.csv").set_index("rel")
    t0 = np.linalg.norm(g[["sx", "sy", "sz"]].to_numpy() - g[["mx", "my", "mz"]].to_numpy(), axis=1) / 343 * 16000
    for r in rows:
        x = []
        for q, t in zip(g.index, t0):
            h, _ = sf.read(S.ROOT[r] / q / "RIR/twin.wav"); x.append((*early(h, t), *early(h, t, True)))
        res[r] = [float(v) for v in np.median(np.array(x), 0)]; print(r, np.round(res[r], 2), flush=True)
    f.write_text(json.dumps(res))


def table(rows, B, U, extra, head):
    o = [f"| RIRs | raw (°) | folded (°) | distance (m) | edge fraction | within-mic r | units correct (of 12) | {head} |", "|" + "---|" * 8]
    for r in rows:
        b = B[r]; o.append(f"| {S.LABEL[r]} | {b['raw_mae_deg']:.1f} | {b['fold_mae_deg']:.1f} | {b['dist_mae_m']:.2f} | {b['edge_fraction']:.2f} | {b['within_mic_r']:+.2f} | {U[r]} | {extra.get(r, '–')} |")
    return o


def report():
    from zeroshot import block
    REP.mkdir(parents=True, exist_ok=True)
    rows = ["twin", "meas", "s00", "s03", *V2, *W1]
    rows = [r for r in rows if (S.OUT / r / "per_entry_preds.csv").exists()]
    with Pool(len(rows)) as p:
        a, u = p.map_async(S.load, rows, 1), p.map_async(S.units, rows, 1)
        P, U = dict(zip(rows, a.get())), dict(zip(rows, u.get()))
    B = {r: block(d) for r, d in P.items()}
    raw = {r: B[r]["raw_mae_deg"] for r in P}; T, M = raw["twin"], raw["meas"]
    sig = {**json.loads((S.OUT / "signal.json").read_text()), **json.loads((S.OUT / "w_signal.json").read_text())}
    cell = {r: d.assign(e=(d.pred_angle_deg - d.gt_angle_deg).abs()).groupby(["array", "source"]).e.mean() for r, d in P.items()}
    ed = lambda r, c: block(P[r][(P[r].array == c[0]) & (P[r].source == c[1])])["edge_fraction"]  # noqa: E731
    o, J = [], {}
    if all(k in P for k in W1):
        k = json.loads((S.DATA / "w1_k.json").read_text())
        g = (raw["s00"] - raw["w1_s00"]) / (raw["s00"] - T); rd = "EXPLAINS" if g >= .6 else "DOES NOT EXPLAIN" if g <= .2 else "PARTIAL"
        g3 = (raw["s03"] - raw["w1_s03"]) / (raw["s03"] - T); J["W1"] = dict(reading=rd, g=g, g_s03_descriptive=g3)
        o += [f"## W1: {rd}, g = {g:+.2f}\n", *table(["twin", "s00", "w1_s00", "s03", "w1_s03", "meas"], B, U, {"w1_s00": f"{g:+.2f}", "w1_s03": f"{g3:+.2f} (descriptive)"}, "g"), "",
              "| configuration | k | HT twin RT60 (s) | matched, scattering 0 (s) | same k, scattering 0.3 (s) |", "|---|---|---|---|---|"]
        o += [f"| {q} | {v['k']:.3f} | {v['twin_all']:.3f} | {v['w1_s00']:.3f} ({v['w1_s00'] / v['twin_all'] - 1:+.1%}) | {v['w1_s03']:.3f} ({v['w1_s03'] / v['twin_all'] - 1:+.1%}) |" for q, v in k.items()] + [""]
    vs = [v for v in V2 if v != "w2_rebuild" and v in P]
    if "w2_rebuild" in P and vs:
        R = raw["w2_rebuild"]; ok = abs(R - T) <= 5; f = {v: (raw[v] - R) / (M - R) for v in vs}
        rd = "BLOCKED" if not ok else "WAVEFORM-SENSITIVE" if max(f.values()) >= .5 else "INSENSITIVE" if max(f.values()) < .2 else "PARTIAL"
        dif = {v: np.array(sig[v]) - np.array(sig["w2_rebuild"]) for v in V2}; chk = {v: bool(np.abs(dif[v]).max() <= .5) for v in ("w2_v1", "w2_v2", "w2_v4")}
        J["W2"] = dict(reading=rd, control_ok=ok, rebuild=R, f=f, energy_check=chk)
        o += [f"## W2: {rd}; rebuild {R:.1f}° against the twin's {T:.1f}° ({'control OK' if ok else 'CONTROL FAILED'})\n", *table(["twin", "w2_rebuild", *vs, "meas"], B, U, {v: f"{f[v]:+.2f}" for v in vs}, "f"), "",
              "Energy after the direct sound relative to it (dB), median over 685 RIRs; in brackets the difference from the rebuild.\n",
              "| RIRs | " + " | ".join(MEAS) + " | all within 0.5 dB |", "|" + "---|" * 6]
        o += [f"| {S.LABEL[v]} | " + " | ".join(f"{a:+.1f} ({b:+.2f})" for a, b in zip(sig[v], dif[v])) + f" | {'–' if v not in chk else 'yes' if chk[v] else '**no**'} |" for v in V2]
        o += [f"| {S.LABEL[r]} | " + " | ".join(f"{a:+.1f}" for a in sig[r]) + " | – |" for r in ("twin", "meas", "s00")]
        big = max(vs, key=lambda v: abs(raw[v] - R))
        o += ["", f"Raw error (°) per array × source; largest change: {S.LABEL[big]}.\n", "| cell | rebuild | " + " | ".join(S.LABEL[v].split(",")[0] for v in vs) + " | measured | f, largest | edge rebuild / largest / measured |", "|" + "---|" * (5 + len(vs))]
        for c in cell["twin"].index:
            a, b, m = cell["w2_rebuild"][c], cell[big][c], cell["meas"][c]
            o.append(f"| {' '.join(c)} | {a:.1f} | " + " | ".join(f"{cell[v][c]:.1f}" for v in vs) + f" | {m:.1f} | {(b - a) / (m - a):+.2f} | {ed('w2_rebuild', c):.2f} / {ed(big, c):.2f} / {ed('meas', c):.2f} |")
    n8 = {r: float((d.pred_angle_deg - d.gt_angle_deg).abs()[d.source != "S8"].mean()) for r, d in P.items()}
    o += ["", "Without S8 (extra), raw (°): " + ", ".join(f"{S.LABEL[r]} {v:.1f}" for r, v in n8.items()) + "."]
    (REP / "tables.md").write_text("\n".join(o) + "\n")
    (REP / "metrics.json").write_text(json.dumps(dict(**J, blocks=B, units=U, raw_without_S8=n8), indent=1, default=float)); print("\n".join(o))


if __name__ == "__main__":
    {"run": lambda: S.run(sys.argv[2:]), "signal": lambda: signal(sys.argv[2:]), "report": report}[sys.argv[1]]()
