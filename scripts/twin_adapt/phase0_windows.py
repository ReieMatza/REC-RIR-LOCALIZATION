#!/usr/bin/env python3
"""Twin-adapt phase 0: which time window of the measured dEchorate RIR breaks the locked model.

Conditions (all 748 measured A0/A1 RIRs, locked model, standard dEchorate protocol):
  twin_le_T{T}        twin up to T ms after the direct peak, measured after (S4 ``hybrid_te_ml``),
                      T in 5, 10, 15, 20, 30, 50. Built with S4's ``crossfade_hybrid`` unchanged.
  twin_in_{a}_{b}     measured everywhere, window [a, b] ms (relative to the direct peak) from the twin.
  meas_in_{a}_{b}     twin everywhere, window [a, b] ms from the measurement.
  measured, twin      reference rows (re-evaluated, not copied).

Window inserts: both RIRs are aligned on their direct peaks (absolute-maximum sample) in a canvas indexed
by the base RIR. The inserted RIR is scaled by one gain so its energy in the 2 ms just after the inner
boundary matches the base (the boundary at ``a`` when a > 0; at ``b`` when a = 0, where the window starts at
the beginning of the response). Each boundary is a 2 ms linear cross-fade centred on it, as in S4.
With a = 0 the construction equals S4's ``twin_early_meas_late`` up to a global gain (removed by the peak
normalisation) and the canvas offset.

Usage:
  python scripts/twin_adapt/phase0_windows.py build
  python scripts/twin_adapt/phase0_windows.py eval --device cuda:0 --conditions ...
  python scripts/twin_adapt/phase0_windows.py table
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

MEAS = Path("/storage/reie/data/dechorate-arr01")
TWIN = Path("/storage/reie/data/dechorate-arr01-twin/exact")
OUT = Path("/storage/reie/experiments/twin-adapt/phase0")
TREES = OUT / "trees"
EVALS = OUT / "evals"
FS = 16000
FADE_MS = 2.0

S4_DIR = Path("/storage/reie/experiments/sim2real-s4-measured-repairs")
CKPT = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
CONFIG = PROJECT / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml"
SPEECH = PROJECT / "config/reie_validation_speech_quick.txt"
NOISE = PROJECT / "config/reie_train_noise.txt"

T_LIST = (5, 10, 15, 20, 30, 50)
WINDOWS = ((0, 5), (5, 10), (10, 20), (5, 20), (20, 50))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def condition_names():
    names = ["measured", "twin"]
    names += [f"twin_le_T{T}" for T in T_LIST]
    names += [f"twin_in_{a}_{b}" for a, b in WINDOWS]
    names += [f"meas_in_{a}_{b}" for a, b in WINDOWS]
    return names


def peak_norm(x):
    p = float(np.max(np.abs(x)))
    return x / p if p > 1e-12 else x


def window_insert(base, ins, peak_b, peak_i, a_ms, b_ms, fade_ms=FADE_MS, fs=FS):
    """Base everywhere except [a, b] ms after the direct peak, which comes from ``ins``."""
    fade = int(round(fade_ms * 1e-3 * fs))
    sa = peak_b + int(round(a_ms * 1e-3 * fs))
    sb = peak_b + int(round(b_ms * 1e-3 * fs))
    shift = peak_b - peak_i
    n = max(len(base), shift + len(ins), sb + fade + 1)
    x = np.zeros(n)
    y = np.zeros(n)
    x[: len(base)] = base
    lo, i_lo = max(0, shift), max(0, -shift)
    y[lo : lo + len(ins) - i_lo] = ins[i_lo:]

    m0 = sa if a_ms > 0 else sb  # inner boundary used for level matching
    w0, w1 = m0, min(n, m0 + fade)
    ex, ey = float(np.sum(x[w0:w1] ** 2)), float(np.sum(y[w0:w1] ** 2))
    gain = np.sqrt(ex / ey) if ex > 1e-18 and ey > 1e-18 else 1.0
    y = y * gain

    w = np.zeros(n)
    if a_ms > 0:
        t0 = max(0, sa - fade // 2)
        w[t0 : t0 + fade] = np.linspace(0.0, 1.0, fade)
        w[t0 + fade :] = 1.0
    else:
        w[:] = 1.0
    t0 = max(0, sb - fade // 2)
    w[t0 : t0 + fade] = np.minimum(w[t0 : t0 + fade], np.linspace(1.0, 0.0, fade))
    w[t0 + fade :] = 0.0
    return (1.0 - w) * x + w * y, float(gain)


def iter_pairs():
    for meta_path in sorted(MEAS.rglob("rotated_metadata.json")):
        rel = meta_path.parent.relative_to(MEAS)
        yield rel, meta_path, MEAS / rel / "RIR" / "rir.wav", TWIN / rel / "RIR" / "twin.wav"


def write_sample(root: Path, rel: Path, meta: dict, wav):
    d = root / rel
    (d / "RIR").mkdir(parents=True, exist_ok=True)
    sf.write(str(d / "RIR" / "rir.wav"), peak_norm(wav).astype(np.float32), FS)
    (d / "rotated_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def build():
    s4 = _load_module(S4_DIR / "build_s4_repairs.py", "s4_build")
    built = [c for c in condition_names() if c not in ("measured", "twin")]
    for c in built:
        if (TREES / c).exists():
            shutil.rmtree(TREES / c)
    gains = []
    n = 0
    for rel, meta_path, mw, tw in iter_pairs():
        meta0 = json.loads(meta_path.read_text(encoding="utf-8"))
        m, fs_m = sf.read(str(mw))
        t, fs_t = sf.read(str(tw))
        assert fs_m == FS and fs_t == FS
        m = np.asarray(m, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        pm, pt = int(np.argmax(np.abs(m))), int(np.argmax(np.abs(t)))
        for T in T_LIST:
            tt = t
            need = pt + int(round((T + 2) * 1e-3 * FS))
            if len(tt) < need:
                tt = np.pad(tt, (0, need - len(tt)))
            hyb = s4.crossfade_hybrid(tt, m, pt, pm, T)
            meta = dict(meta0, twin_adapt_phase0={"condition": f"twin_le_T{T}", "T_ms": T})
            write_sample(TREES / f"twin_le_T{T}", rel, meta, hyb)
        for a, b in WINDOWS:
            h, g = window_insert(m, t, pm, pt, a, b)
            meta = dict(meta0, twin_adapt_phase0={"condition": f"twin_in_{a}_{b}", "gain": g})
            write_sample(TREES / f"twin_in_{a}_{b}", rel, meta, h)
            gains.append({"rir": str(rel), "cond": f"twin_in_{a}_{b}", "gain": g})
            h, g = window_insert(t, m, pt, pm, a, b)
            meta = dict(meta0, twin_adapt_phase0={"condition": f"meas_in_{a}_{b}", "gain": g})
            write_sample(TREES / f"meas_in_{a}_{b}", rel, meta, h)
            gains.append({"rir": str(rel), "cond": f"meas_in_{a}_{b}", "gain": g})
        n += 1
        if n % 100 == 0:
            print(f"built {n}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(gains).to_csv(OUT / "window_gains.csv", index=False)
    print(f"build done n={n}", flush=True)


def dataset_root(cond: str) -> Path:
    if cond == "measured":
        return MEAS
    if cond == "twin":
        return TWIN
    return TREES / cond


def evaluate(conds, device, batch_size, num_workers):
    from scripts.eval_but import run

    for cond in conds:
        out_dir = EVALS / cond
        if (out_dir / "per_entry_preds.csv").is_file():
            print(f"skip {cond} (done)", flush=True)
            continue
        print(f"\n===== phase0 eval {cond} =====", flush=True)
        run(
            config_path=CONFIG, checkpoint_path=CKPT, but_csv=None, dataset_root=dataset_root(cond),
            speech_txt=SPEECH, noise_txt=NOISE, clips_per_rir=20, seq_len=4.0, snr_range=(20.0, 20.0),
            noisy_proportion=1.0, out_dir=out_dir, device_str=device, no_room_conditioning=False,
            estimate_rt60=False, batch_size=batch_size, num_workers=num_workers, seed=42,
            filter_to_film_volume_range=True, film_mode="normal", volume_mode="drop",
        )


def table():
    s4e = _load_module(S4_DIR / "run_s4_eval.py", "s4_eval")
    rows, full = [], {}
    for cond in condition_names():
        p = EVALS / cond / "per_entry_preds.csv"
        if not p.is_file():
            print(f"missing {cond}")
            continue
        r = s4e.aggregate(p)
        full[cond] = r
        o, w = r["overall_clip"], r["without_S8"]
        rows.append({
            "condition": cond, "n_rirs": o["n_rirs"],
            "raw_mae_deg": o["raw_mae_deg"], "fold_mae_deg": o["fold_mae_deg"],
            "dist_mae_m": o["dist_mae_m"], "edge_fraction": o["edge_fraction"],
            "corr_angle": o["corr_angle"], "corr_dist": o["corr_dist"],
            "noS8_raw_mae_deg": w["raw_mae_deg_rir_median"], "noS8_fold_mae_deg": w["fold_mae_deg_rir_median"],
            "noS8_dist_mae_m": w["dist_mae_m_rir_median"], "noS8_edge_fraction": w["edge_fraction"],
            "noS8_n_rirs": w["n_rirs"],
        })
    pd.DataFrame(rows).to_csv(OUT / "phase0_table.csv", index=False)
    (OUT / "phase0_summary.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "table"])
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "eval":
        evaluate(a.conditions or condition_names(), a.device, a.batch_size, a.num_workers)
    else:
        table()


if __name__ == "__main__":
    main()
