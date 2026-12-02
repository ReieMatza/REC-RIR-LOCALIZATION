#!/usr/bin/env python3
"""Non-specular early energy test (EXPERIMENTS_NONSPECULAR.md). Evaluation and signal processing only.

Subcommands: maskcheck | part1-build | part1-eval --conds ... | part2-build | part2-eval | report | spotcheck

Edit region for W: [p - 0.6 ms, p + W] around the direct peak p (abs-max), 0.1 ms raised-cosine edges. The lower
bound is the lower edge of the direct-pulse mask; the samples further before p (pre-onset noise; the dEchorate
direct peak sits 4-12 ms into the file) are left unchanged. R-meas follows phase 0's construction
(measured from the start of the RIR to W, inserted into the twin); for W = 5 it is phase 0's "meas_in_0_5".
Specular mask m(t): 1 within +-0.5 ms of p and +-HALF ms (0.3 ms, or as widened) of every image-source arrival of
any order up to W after the direct sound, c = 345.844 m/s, 0.1 ms raised-cosine edges, union by maximum.
Twin aligned on the measured direct peak and scaled so its direct-peak value (sign included) equals the measured.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import hilbert

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/twin_adapt", REPO / "scripts/nearwall_echo"):
    sys.path.insert(0, str(p))
import nearwall_echo as nw  # noqa: E402

FS = 16000
C = 345.844
MEAS, TWIN = nw.MEAS, nw.TWIN
OUT = Path("/storage/reie/experiments/nonspecular")
TREES, EVALS = OUT / "trees", OUT / "evals"
REPORT = Path("/storage/reie/experiments/twin-adapt/reports/nonspecular")
EDGE = 0.1e-3
DIRECT_HALF = 0.5e-3
PRE = 0.6e-3
CONDS = ["R-meas", "C1", "C2", "C2-noise", "C4"]
SPEC_HALF = {"value": 0.3e-3}  # may be widened by maskcheck (written to OUT/mask_params.json)


def spec_half():
    f = OUT / "mask_params.json"
    return json.loads(f.read_text())["half_s"] if f.exists() else SPEC_HALF["value"]


def image_delays(mic, src, L, W, c=C):
    """Delays after the direct sound (s) of all image sources with delay <= W (any order)."""
    mic, src, L = (np.asarray(v, float) for v in (mic, src, L))
    d0 = np.linalg.norm(mic - src)
    rmax = d0 + c * W + 1e-9
    out = []
    rng = [range(-int(np.ceil(rmax / (2 * L[k]))) - 1, int(np.ceil(rmax / (2 * L[k]))) + 2) for k in range(3)]
    for n in itertools.product(*rng):
        for u in itertools.product((0, 1), repeat=3):
            img = np.array([(1 - 2 * u[k]) * src[k] + 2 * n[k] * L[k] for k in range(3)])
            d = np.linalg.norm(mic - img)
            if d <= rmax and not (all(x == 0 for x in n) and all(x == 0 for x in u)):
                out.append((d - d0) / c)
    return np.array(sorted(out))


def soft_box(n, lo, hi, edge=EDGE, fs=FS):
    """1 on [lo, hi] (samples, float), raised-cosine edges of `edge` seconds outside."""
    t = np.arange(n, dtype=float)
    e = edge * fs
    w = np.zeros(n)
    w[(t >= lo) & (t <= hi)] = 1.0
    a = (t > hi) & (t < hi + e)
    w[a] = 0.5 * (1 + np.cos(np.pi * (t[a] - hi) / e))
    b = (t < lo) & (t > lo - e)
    w[b] = 0.5 * (1 + np.cos(np.pi * (lo - t[b]) / e))
    return w


def spec_mask(n, p, delays, W, half):
    m = soft_box(n, p - DIRECT_HALF * FS, p + DIRECT_HALF * FS)
    # arrivals up to W + half + edge: an arrival just after W still reaches into the region's soft edge
    for d in delays[delays <= W + half + EDGE]:
        c = p + d * FS
        m = np.maximum(m, soft_box(n, c - half * FS, c + half * FS))
    return m


def region(n, p, W):
    return soft_box(n, p - PRE * FS, p + W * FS)


# Direct peak. The abs-max is not the direct sound in 42 / 748 twins (a stronger coincident reflection), which put
# the specular mask in the wrong place (mask check: twin N/S up to +1.4 dB). Direct peaks are therefore located
# around the geometric direct arrival: twin = abs-max within +-0.5 ms of d0 / 343 m/s (gpuRIR's speed of sound);
# measured = abs-max within +-1 ms of twin direct + loudspeaker latency (median alignment shift of the pair files:
# directional -1 sample, omnidirectional +23 samples).
LATENCY = {"directional": -1, "omnidirectional": 23}


def direct_peaks(m, t, meta):
    mic, src, _ = geometry(meta)
    d0 = float(np.linalg.norm(np.asarray(mic) - np.asarray(src)))
    c_t = int(round(d0 / 343.0 * FS))
    w = int(0.0005 * FS)
    pt = c_t - w + int(np.argmax(np.abs(t[max(0, c_t - w):c_t + w + 1]))) if c_t - w >= 0 else int(np.argmax(np.abs(t[:c_t + w + 1])))
    c_m = pt + LATENCY.get(str(meta["scenario"].get("src_type")), 0)
    w2 = int(0.001 * FS)
    lo = max(0, c_m - w2)
    pm = lo + int(np.argmax(np.abs(m[lo:c_m + w2 + 1])))
    return pm, pt


def aligned_twin(m, t, meta=None):
    if meta is not None:
        pm, pt = direct_peaks(m, t, meta)
    else:
        pm, pt = int(np.argmax(np.abs(m))), int(np.argmax(np.abs(t)))
    out = np.zeros(len(m))
    s = pm - pt
    lo_o, lo_t = max(0, s), max(0, -s)
    k = min(len(m) - lo_o, len(t) - lo_t)
    out[lo_o:lo_o + k] = t[lo_t:lo_t + k]
    g = m[pm] / out[pm] if abs(out[pm]) > 1e-12 else 0.0
    return out * g, pm


def decompose(h, p, delays, W, half):
    n = len(h)
    m = spec_mask(n, p, delays, W, half)
    r = region(n, p, W)
    return h * m * r, h * (1 - m) * r, m, r


def geometry(meta):
    r = meta["rotated"]
    return ((r["mic_x"], r["mic_y"], r["mic_z"]), (r["source_x"], r["source_y"], r["source_z"]),
            (r["room_sz_x"], r["room_sz_y"], r["room_sz_z"]))


def iter_rirs():
    for mp in sorted(MEAS.rglob("rotated_metadata.json")):
        rel = mp.parent.relative_to(MEAS)
        meta = json.loads(mp.read_text())
        m, _ = sf.read(str(MEAS / rel / "RIR/rir.wav"), dtype="float64")
        t, _ = sf.read(str(TWIN / rel / "RIR/twin.wav"), dtype="float64")
        yield rel, meta, m, t


def energy(x):
    return float(np.sum(x ** 2))


# ----------------------------------------------------------------------------------------- mask check
def maskcheck(half=None):
    half = half or SPEC_HALF["value"]
    rows = []
    for rel, meta, m, t in iter_rirs():
        ta, p = aligned_twin(m, t, meta)
        mic, src, L = geometry(meta)
        dl = image_delays(mic, src, L, 0.0106)
        row = {"rel": str(rel), "source": rel.parts[2]}
        for W in (0.005, 0.010):
            Sm, Nm, mk, r = decompose(m, p, dl, W, half)
            St, Nt, _, _ = decompose(ta, p, dl, W, half)
            seg = slice(p, p + int(W * FS))
            dir_e = energy(m[max(0, p - int(DIRECT_HALF * FS)):p + int(DIRECT_HALF * FS) + 1])
            k = int(W * 1e3)
            row.update({f"coverage_{k}": float((mk[seg] > 0.5).mean()), f"n_arrivals_{k}": int((dl <= W).sum()),
                        f"meas_N_over_S_db_{k}": 10 * np.log10(energy(Nm) / energy(Sm)),
                        f"twin_N_over_S_db_{k}": 10 * np.log10(max(energy(Nt), 1e-30) / energy(St)),
                        f"meas_N_over_direct_{k}": energy(Nm) / dir_e})
        rows.append(row)
    df = pd.DataFrame(rows)
    tab = pd.read_csv(nw.OUT / "rir_table.csv").set_index("rel")[["near_wall_reflective", "group"]]
    df = df.join(tab, on="rel")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"maskcheck_half{round(half * 1e4)}.csv", index=False)
    for k in (5, 10):
        c = df[f"coverage_{k}"]
        tw = df[f"twin_N_over_S_db_{k}"]
        print(f"W={k} ms: coverage median {c.median():.2f} [{c.min():.2f}, {c.max():.2f}]; arrivals median "
              f"{df[f'n_arrivals_{k}'].median():.0f}; meas N/S dB median {df[f'meas_N_over_S_db_{k}'].median():.1f}; "
              f"twin N/S dB median {tw.median():.1f} (max {tw.max():.1f}; share > -20 dB {(tw > -20).mean():.2f})")
    return df


# ----------------------------------------------------------------------------------------- part 1
def part1_build():
    import phase0_windows as p0
    half = spec_half()
    rng = np.random.default_rng(2026)
    rows = []
    trees = {f"{c}_W{w}": {} for c in CONDS for w in (5, 10)}
    for i, (rel, meta, m, t) in enumerate(iter_rirs()):
        ta, p = aligned_twin(m, t, meta)
        mic, src, L = geometry(meta)
        dl = image_delays(mic, src, L, 0.0106)
        pt = int(np.argmax(np.abs(t)))
        for W, k in ((0.005, 5), (0.010, 10)):
            S, N, mk, r = decompose(m, p, dl, W, half)
            # R-meas: phase-0 construction (twin base, measured from the start to W)
            # (phase-0 alignment on the abs-max of each RIR, as phase 0's "measured in [0, 5]")
            trees[f"R-meas_W{k}"][rel], _ = p0.window_insert(t, m, pt, int(np.argmax(np.abs(m))), 0, k)
            # C1: twin with the region replaced by g * S; one gain matched in the 2 ms after W (phase 0 rule)
            a, b = p + int(W * FS), p + int((W + 0.002) * FS)
            et, em = energy(ta[a:b]), energy(m[a:b])
            g = np.sqrt(et / em) if em > 1e-18 and et > 1e-18 else 1.0
            trees[f"C1_W{k}"][rel] = ta * (1 - r) + g * S
            # C2: twin + measured N (no extra gain)
            trees[f"C2_W{k}"][rel] = ta + N
            # C2-noise: twin + Gaussian noise with N's envelope (Hilbert magnitude, 0.25 ms moving average), same energy
            env = np.convolve(np.abs(hilbert(N)), np.ones(4) / 4, mode="same")
            z = rng.standard_normal(len(N)) * env * r
            z *= np.sqrt(energy(N) / max(energy(z), 1e-30))
            trees[f"C2-noise_W{k}"][rel] = ta + z
            # C4: measured with N removed
            trees[f"C4_W{k}"][rel] = m - N
            rows.append({"rel": str(rel), "W_ms": k, "C1_gain": g})
    pd.DataFrame(rows).to_csv(OUT / "part1_build_params.csv", index=False)
    for name, ed in trees.items():
        root = TREES / name
        if root.exists():
            shutil.rmtree(root)
        for rel, h in ed.items():
            d = root / rel
            (d / "RIR").mkdir(parents=True)
            shutil.copy2(MEAS / rel / "rotated_metadata.json", d / "rotated_metadata.json")
            sf.write(str(d / "RIR/rir.wav"), nw.peak_norm(h).astype(np.float32), FS)
        print(name, len(ed), flush=True)


def part1_eval(conds, device):
    from scripts.eval_but import run
    EVALS.mkdir(parents=True, exist_ok=True)
    refs = {"measured": nw.PHASE0 / "measured", "twin": nw.PHASE0 / "twin", "R-meas_W5": nw.PHASE0 / "meas_in_0_5"}
    for k, src in refs.items():
        d = EVALS / k
        if not (d / "per_entry_preds.csv").is_file():
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "per_entry_preds.csv", d / "per_entry_preds.csv")
    for c in conds:
        od = EVALS / c
        if (od / "per_entry_preds.csv").is_file():
            continue
        run(config_path=nw.CONFIG, checkpoint_path=nw.CKPT, but_csv=None, dataset_root=TREES / c,
            speech_txt=REPO / "config/reie_validation_speech_quick.txt", noise_txt=REPO / "config/reie_train_noise.txt",
            clips_per_rir=20, seq_len=4.0, snr_range=(20.0, 20.0), noisy_proportion=1.0, out_dir=od, device_str=device,
            no_room_conditioning=False, estimate_rt60=False, batch_size=32, num_workers=4, seed=42,
            filter_to_film_volume_range=True, film_mode="normal", volume_mode="drop")


# ----------------------------------------------------------------------------------------- part 2
def part2_build():
    half = spec_half()
    mc = pd.read_csv(OUT / f"maskcheck_half{round(half * 1e4)}.csv")
    target = float(mc["meas_N_over_direct_5"].median())
    chosen = pd.read_csv(nw.OUT / "part2c/chosen.csv")
    loc = pd.read_csv(nw.CORPUS / "rir_localization.csv").set_index("rir_path")
    meas_list = list(iter_rirs())
    rng = np.random.default_rng(7)
    root = OUT / "part2"
    if root.exists():
        shutil.rmtree(root)
    lists = {"ref": list(chosen.path)}
    csv_rows = []
    W = 0.005
    for lvl_name, lvl in (("half", 0.5), ("x1", 1.0), ("x2", 2.0)):
        for kind in ("P2a", "P2b"):
            lists[f"{kind}_{lvl_name}"] = []
    for path in chosen.path:
        d0 = dict(np.load(path, allow_pickle=True))
        h = d0["rir"].ravel().astype(np.float64)
        p = int(np.argmax(np.abs(h)))
        dir_e = energy(h[max(0, p - int(DIRECT_HALF * FS)):p + int(DIRECT_HALF * FS) + 1])
        r = region(len(h), p, W)
        # P2a donor: N of a random measured RIR, aligned on its direct peak
        rel, meta, m, t = meas_list[int(rng.integers(len(meas_list)))]
        _, pm = aligned_twin(m, t, meta)
        mic, src, L = geometry(meta)
        _, N, _, _ = decompose(m, pm, image_delays(mic, src, L, W + 0.0006), W, half)
        donor = np.zeros(len(h))
        lo = pm - int(PRE * FS) - 4
        seg = N[lo:pm + int(W * FS) + 4]
        a = p - int(PRE * FS) - 4
        a0 = max(0, a)
        donor[a0:a0 + len(seg) - (a0 - a)] = seg[a0 - a:][: len(h) - a0]
        # P2b: Gaussian noise, exponential envelope (1.5 ms) from the direct peak, on the region
        tt = (np.arange(len(h)) - p) / FS
        nz = rng.standard_normal(len(h)) * np.exp(-np.clip(tt, 0, None) / 1.5e-3) * r * (tt >= 0)
        for kind, base in (("P2a", donor), ("P2b", nz)):
            base = base * np.sqrt(dir_e / max(energy(base), 1e-30))  # unit N-to-direct ratio
            for lvl_name, lvl in (("half", 0.5), ("x1", 1.0), ("x2", 2.0)):
                hh = h + base * np.sqrt(lvl * target)
                d = dict(d0)
                d["rir"] = hh.astype(np.float32).reshape(d0["rir"].shape)
                q = root / f"{kind}_{lvl_name}" / Path(path).name
                q.parent.mkdir(parents=True, exist_ok=True)
                np.savez(q, **d)
                lists[f"{kind}_{lvl_name}"].append(str(q))
                csv_rows.append({"rir_path": str(q), "angle_deg": loc.loc[path, "angle_deg"], "radius_m": loc.loc[path, "radius_m"]})
    for k, v in lists.items():
        (root / f"{k}.txt").write_text("\n".join(v) + "\n")
    pd.concat([loc.reset_index(), pd.DataFrame(csv_rows)]).to_csv(root / "localization_with_edits.csv", index=False)
    (root / "params.json").write_text(json.dumps({"target_N_over_direct_energy": target, "W_ms": 5}))
    print("target N/direct energy ratio", target)


def part2_eval(device):
    import toml
    import torch
    import eval_ckpt as ev
    from scripts.eval_audio_vs_film import _build_eval_dataloader
    from trainer_inferencer.utils import initialize_module

    root = OUT / "part2"
    cfg = toml.load(nw.CONFIG)
    cfg["dataloader"]["args"]["localization_csv"] = str(root / "localization_with_edits.csv")
    dl = cfg["dataloader"]["args"]
    model, _, _, _ = ev.load_model(nw.CKPT, device)
    tf = initialize_module(cfg["acoustic"]["path"], cfg["acoustic"]["args"])
    names = ["ref"] + [f"{k}_{l}" for k in ("P2a", "P2b") for l in ("half", "x1", "x2")]
    for name in names:
        loader, _ = _build_eval_dataloader(cfg, snr_range=[5, 20], rir_pathlist=str(root / f"{name}.txt"),
                                           src_pathlist=str(nw.C2 / "reie_test_speech_heldout_c2.txt"),
                                           noise_pathlist=str(nw.C2 / "reie_test_noise_heldout_c2.txt"),
                                           batchsize=16, seed=int(dl["seeds"][2]), seq_len=float(dl["seq_lenlist"][2]), num_workers=2)
        rows = []
        with torch.no_grad():
            for b in loader:
                o = model(tf.preprocess(tf.stft(b[0].to(device), output_type="complex")), room_params=b[7].to(device))
                for i in range(len(b[0])):
                    rows.append({"rir_path": b[4][i], "pred_a": int(o[3][i].argmax()), "gt_a": int(b[5][i]),
                                 "pred_rad": int(o[4][i].argmax()), "gt_rad": int(b[6][i])})
        pd.DataFrame(rows).to_csv(root / f"preds_{name}.csv", index=False)
        print(name, len(rows), flush=True)


# ----------------------------------------------------------------------------------------- report tables
def report():
    REPORT.mkdir(parents=True, exist_ok=True)
    half = spec_half()
    tab = pd.read_csv(nw.OUT / "rir_table.csv").set_index("rel")[["near_wall_reflective", "group"]]
    names = ["measured", "twin"] + [f"{c}_W{w}" for w in (5, 10) for c in CONDS]
    P = {}
    for n in names:
        d = nw.load_cond.__wrapped__(n) if hasattr(nw.load_cond, "__wrapped__") else None
        import eval_ckpt as ev
        d = ev.load_preds(EVALS / n / "per_entry_preds.csv")
        d["rel"] = d["room"] + "/" + d["mic"] + "/" + d["source"]
        P[n] = d.join(tab, on="rel")
    hdr = ("| condition | subset | n RIRs | raw clip | raw RIR | folded clip | folded RIR | dist clip (m) | edge | r(angle) |\n"
           "|---|---|---|---|---|---|---|---|---|---|")
    lines = [hdr]
    res = {}
    for n in names:
        for sub, f in (("overall", lambda d: d), ("without S8", lambda d: d[d.source != "S8"])):
            m = nw.metr(f(P[n]))
            res[(n, sub)] = m
            lines.append(f"| {n} | {sub} | {m['n_rirs']} | {m['raw_clip']:.1f} | {m['raw_rir']:.1f} | {m['fold_clip']:.1f} | "
                         f"{m['fold_rir']:.1f} | {m['dist_clip']:.3f} | {m['edge']:.2f} | {m['corr']:+.2f} |")
    S = ["S0", "S1", "S2", "S3", "S6", "S7", "S8"]
    src = ["| condition | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    nwr = ["| condition | near wall reflective: n / raw clip / edge | near wall absorbent: n / raw clip / edge |", "|---|---|---|"]
    for n in names:
        d = P[n]
        src.append(f"| {n} | " + " | ".join(f"{nw.metr(d[d.source == s])['raw_clip']:.1f} / {nw.metr(d[d.source == s])['edge']:.2f}" for s in S) + " |")
        dn = d[d.source != "S8"]
        a, b = nw.metr(dn[dn.near_wall_reflective == 1]), nw.metr(dn[dn.near_wall_reflective == 0])
        nwr.append(f"| {n} | {a['n_rirs']} / {a['raw_clip']:.1f} / {a['edge']:.2f} | {b['n_rirs']} / {b['raw_clip']:.1f} / {b['edge']:.2f} |")
    # mask checks
    mc = pd.read_csv(OUT / f"maskcheck_half{round(half * 1e4)}.csv")
    q = lambda s: f"{s.median():.1f} [{s.quantile(.25):.1f}, {s.quantile(.75):.1f}]"
    mk = ["| W | coverage median [min, max] | arrivals (median) | measured N/S dB median [q25, q75] | twin N/S dB median [q25, q75] | twin N/S > −20 dB (share) | measured N/direct energy median |",
          "|---|---|---|---|---|---|---|"]
    for k in (5, 10):
        c = mc[f"coverage_{k}"]
        mk.append(f"| {k} ms | {c.median():.2f} [{c.min():.2f}, {c.max():.2f}] | {mc[f'n_arrivals_{k}'].median():.0f} | "
                  f"{q(mc[f'meas_N_over_S_db_{k}'])} | {q(mc[f'twin_N_over_S_db_{k}'])} | {(mc[f'twin_N_over_S_db_{k}'] > -20).mean():.2f} | "
                  f"{mc[f'meas_N_over_direct_{k}'].median():.3f} |")
    mks = ["| W | " + " | ".join(S) + " | near wall reflective | absorbent |", "|---|" + "---|" * (len(S) + 2)]
    for k in (5, 10):
        col = f"meas_N_over_S_db_{k}"
        mks.append(f"| {k} ms | " + " | ".join(f"{mc[mc.source == s][col].median():.1f}" for s in S) +
                   f" | {mc[mc.near_wall_reflective == 1][col].median():.1f} | {mc[mc.near_wall_reflective == 0][col].median():.1f} |")
    # part 2
    p2 = ["| condition | n | raw MAE | folded MAE | dist MAE (m) | edge | edge base rate | r(angle) |", "|---|---|---|---|---|---|---|---|"]
    r2 = {}
    for n in ["ref"] + [f"{k}_{l}" for k in ("P2a", "P2b") for l in ("half", "x1", "x2")]:
        d = pd.read_csv(OUT / f"part2/preds_{n}.csv")
        r2[n] = {"n": len(d), "raw": float((d.pred_a - d.gt_a).abs().mean()), "fold": float(nw.fold(d.pred_a, d.gt_a).mean()),
                 "dist": float((d.pred_rad - d.gt_rad).abs().mean() * 0.25), "edge": nw.edge(d.pred_a), "base": nw.edge(d.gt_a),
                 "corr": float(np.corrcoef(d.pred_a, d.gt_a)[0, 1])}
        m = r2[n]
        p2.append(f"| {n} | {m['n']} | {m['raw']:.1f} | {m['fold']:.1f} | {m['dist']:.3f} | {m['edge']:.2f} | {m['base']:.2f} | {m['corr']:+.2f} |")
    # verdict
    E = lambda n: res[(n, "without S8")]["edge"]
    meas = E("measured")
    crit = {}
    for w in (5, 10):
        crit[w] = {"1_C2_ge_0.40": E(f"C2_W{w}") >= 0.40, "2_C1_le_0.15": E(f"C1_W{w}") <= 0.15,
                   "3_C4_le_half_measured": E(f"C4_W{w}") <= 0.5 * meas}
    c4 = r2["P2a_x1"]["edge"] >= 0.30 or r2["P2b_x1"]["edge"] >= 0.30
    ref_ok = abs(r2["ref"]["edge"] - r2["ref"]["base"]) <= 0.05
    confirmed = all(crit[5].values()) or all(crit[10].values())
    confirmed = confirmed and c4 and ref_ok
    # allow mixing windows: each of items 1-3 met at W=5, or at W=10 if W=5 misses it
    mixed = all(crit[5][k] or crit[10][k] for k in crit[5]) and c4 and ref_ok
    refuted = E("C2_W5") < 0.15 and E("C2_W10") < 0.15 and r2["P2a_x1"]["edge"] < 0.15 and r2["P2b_x1"]["edge"] < 0.15
    verdict = "CONFIRMED" if (confirmed or mixed) else ("REFUTED" if refuted else "PARTIAL")
    vals = {f"W{w}": {n: E(f"{n}_W{w}") for n in CONDS} for w in (5, 10)}
    vals["measured"] = meas
    vals["twin"] = E("twin")
    out = {"verdict": verdict, "criteria": {str(k): v for k, v in crit.items()}, "item4": c4, "ref_near_base": ref_ok,
           "edges_without_S8": vals, "part2": r2, "spec_half_ms": half * 1e3}
    (REPORT / "results.json").write_text(json.dumps(out, indent=2, default=float))
    text = "\n".join(["## Mask checks", *mk, "", "Measured N/S (dB), median per source and near wall:", *mks, "",
                      "## Part 1", *lines, "", "### Per source (raw clip / edge)", *src, "", "### Near wall (without S8)", *nwr,
                      "", "## Part 2", *p2, "", f"VERDICT: {verdict}", json.dumps(out["criteria"]), f"item4 {c4} ref_near_base {ref_ok}"])
    (OUT / "report_tables.md").write_text(text)
    print(text)


def spotcheck():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    half = spec_half()
    rirs = list(iter_rirs())
    tab = pd.read_csv(nw.OUT / "rir_table.csv").set_index("rel")
    picks = []
    for s, refl in (("S1", 1), ("S2", 0), ("S6", 0)):
        for rel, meta, m, t in rirs:
            if rel.parts[2] == s and tab.loc[str(rel), "near_wall_reflective"] == refl:
                picks.append((rel, meta, m, t))
                break
    fig, ax = plt.subplots(len(picks), 1, figsize=(9, 3.2 * len(picks)))
    for a, (rel, meta, m, t) in zip(ax, picks):
        ta, p = aligned_twin(m, t, meta)
        mic, src, L = geometry(meta)
        dl = image_delays(mic, src, L, 0.0106)
        S, N, mk, r = decompose(m, p, dl, 0.005, half)
        c2, _ = sf.read(str(TREES / "C2_W5" / rel / "RIR/rir.wav"))
        sl = slice(max(0, p - 16), p + 160)
        tt = (np.arange(len(m))[sl] - p) / FS * 1e3
        sc = 1 / abs(m[p])
        for y, lab, lw in ((m, "measured", 1.2), (S, "S (specular)", 0.8), (N, "N (non-specular)", 0.8), (ta, "twin (aligned)", 0.8)):
            a.plot(tt, y[sl] * sc, label=lab, lw=lw)
        a.plot(tt, c2[sl] * (abs(m[p]) / max(abs(c2[p]), 1e-12)) * sc, label="C2 (W=5)", lw=0.8, ls="--")
        a.fill_between(tt, -1.1, 1.1, where=mk[sl] > 0.5, color="grey", alpha=0.12, label="specular mask")
        a.set_ylim(-1.1, 1.1); a.set_title(f"{rel}  ({'reflective' if tab.loc[str(rel), 'near_wall_reflective'] else 'absorbent'} near wall)", fontsize=9)
        a.legend(fontsize=6, ncol=3)
    ax[-1].set_xlabel("ms after the direct peak")
    plt.tight_layout(); plt.savefig(REPORT / "spotcheck_first10ms.png", dpi=110); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--conds", nargs="*", default=[f"{c}_W{w}" for w in (5, 10) for c in CONDS if not (c == "R-meas" and w == 5)])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--half-ms", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "maskcheck":
        maskcheck(a.half_ms * 1e-3 if a.half_ms else None)
    elif a.cmd == "part1-build":
        part1_build()
    elif a.cmd == "part1-eval":
        part1_eval(a.conds, a.device)
    elif a.cmd == "part2-build":
        part2_build()
    elif a.cmd == "part2-eval":
        part2_eval(a.device)
    elif a.cmd == "report":
        report()
    elif a.cmd == "spotcheck":
        spotcheck()


if __name__ == "__main__":
    main()
