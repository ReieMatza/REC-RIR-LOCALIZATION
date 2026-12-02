#!/usr/bin/env python3
"""Near-wall echo test (EXPERIMENTS_NEARWALL_ECHO.md). Evaluation and signal processing only, locked model.

Subcommands
  part1-build        echo location / groups / edits E1, E1-fixed, E1-control, E2, E3, E4, E5 -> trees + rir_table.csv
  part1-eval         eval_but on given condition trees (standard dEchorate protocol)
  part2a             echo levels on the synthetic corpus (5000 test + 5000 random train) vs measured / twin
  part2b             locked-model predictions on the cached round-2 synthetic test set, binned by echo level / delay
  part2c-build       echo gain -6 / -12 / -40 dB and shifted-window control on the first 1000 clean test RIRs
  part2c-eval        round-2 protocol evaluation of the 2c conditions
  report             tables, plots, verdict -> report.md

Definitions follow the plan. Speed of sound: 345.844 m/s for dEchorate (measured and twin, as specified); 343 m/s
for the synthetic corpus (the speed gpuRIR simulated it with; the location window is +-0.25 ms either way).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/twin_adapt"))

FS = 16000
C_DE = 345.844
C_SIM = 343.0
MEAS = Path("/storage/reie/data/dechorate-arr01")
TWIN = Path("/storage/reie/data/dechorate-arr01-twin/exact")
OUT = Path("/storage/reie/experiments/nearwall-echo")
TREES = OUT / "trees"
EVALS = OUT / "evals"
REPORT = Path("/storage/reie/experiments/twin-adapt/reports/nearwall-echo")
CKPT = Path("/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar")
CONFIG = REPO / "config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml"
CORPUS = Path("/storage/reie/data/rec-rir/rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033")
TEST_LIST = REPO / "config/rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033/reie-test-rir.txt"
TRAIN_LIST = REPO / "config/rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033/reie-train-rir.txt"
SYN_CACHE = Path("/storage/reie/experiments/a4a-metadata-importance-full-test/full_test_cache_c2.pt")
PHASE0 = Path("/storage/reie/experiments/twin-adapt/phase0/evals")
# C2 held-out lists: committed in 0fb6b1f (not on this branch); extracted with `git show 0fb6b1f:config/<f>`.
C2 = OUT / "c2_lists"

HALF, EDGE = 0.3e-3, 0.1e-3           # echo window +-0.3 ms, raised-cosine edges 0.1 ms
DHALF = 0.5e-3                       # direct pulse +-0.5 ms (E4)
LOC = int(round(0.25e-3 * FS))       # echo search +-0.25 ms
SURFACE_ORDER = ("floor", "ceiling", "west", "south", "east", "north")
WALL_TO_SURFACE = {"x0": "west", "xL": "east", "y0": "south", "yL": "north"}
CONDS_MEAS = ["E1", "E1-fixed", "E1-control", "E4", "E5"]
CONDS_TWIN = ["E2", "E3"]


# ----------------------------------------------------------------------------------------- signal helpers
def window(n, center, half=HALF, edge=EDGE, fs=FS):
    t = (np.arange(n) - center) / fs
    d = np.abs(t)
    w = np.zeros(n)
    w[d <= half] = 1.0
    m = (d > half) & (d < half + edge)
    w[m] = 0.5 * (1 + np.cos(np.pi * (d[m] - half) / edge))
    return w


def apply_gain(h, center, g, half=HALF):
    return h * (1.0 + (g - 1.0) * window(len(h), center, half=half))


def peak_norm(x):
    p = float(np.max(np.abs(x)))
    return x / p if p > 1e-12 else x


def first_order_delays(mic, src, L, c):
    """Delays (s) after the direct sound of the six first-order images; key 'y0' is the near-wall echo."""
    mic, src = np.asarray(mic, float), np.asarray(src, float)
    sx, sy, sz = src
    imgs = {"y0": (sx, -sy, sz), "yL": (sx, 2 * L[1] - sy, sz), "x0": (-sx, sy, sz),
            "xL": (2 * L[0] - sx, sy, sz), "z0": (sx, sy, -sz), "zL": (sx, sy, 2 * L[2] - sz)}
    d0 = np.linalg.norm(mic - src)
    return {k: (np.linalg.norm(mic - np.array(v)) - d0) / c for k, v in imgs.items()}


def echo_analysis(h, delays):
    """Direct peak (abs-max), near-wall echo peak (abs-max within +-0.25 ms of direct + tau), level, group."""
    h = np.asarray(h, float)
    p = int(np.argmax(np.abs(h)))
    tau = delays["y0"]
    c = p + int(round(tau * FS))
    lo, hi = max(0, c - LOC), min(len(h), c + LOC + 1)
    te = lo + int(np.argmax(np.abs(h[lo:hi]))) if hi > lo else c
    a = abs(h[te]) / abs(h[p]) if abs(h[p]) > 0 else float("nan")
    others = [v for k, v in delays.items() if k != "y0"]
    overlapping = tau < 0.6e-3 or any(abs(v - tau) <= 0.4e-3 for v in others)
    return {"p_direct": p, "t_echo": te, "tau_ms": 1e3 * tau, "a": float(a), "overlapping": bool(overlapping)}


def control_center(te, p, delays):
    """Shifted-window centre: t_e + 2.5 ms, or + 3.5 ms if a first-order reflection is within +-0.5 ms of it."""
    for off in (2.5e-3, 3.5e-3):
        c = te + int(round(off * FS))
        t_rel = (c - p) / FS
        if not any(abs(v - t_rel) <= 0.5e-3 for v in delays.values()):
            return c, off
    return te + int(round(3.5e-3 * FS)), 3.5e-3


# ----------------------------------------------------------------------------------------- part 1
def room_flags(env_id):
    code = {"020002": "010001"}.get(str(env_id), str(env_id))
    return dict(zip(SURFACE_ORDER, (int(ch) for ch in code)))


def part1_build():
    rows = []
    edited = {c: {} for c in CONDS_MEAS + CONDS_TWIN}
    for mp in sorted(MEAS.rglob("rotated_metadata.json")):
        rel = mp.parent.relative_to(MEAS)
        meta = json.loads(mp.read_text())
        r = meta["rotated"]
        mic = (r["mic_x"], r["mic_y"], r["mic_z"])
        src = (r["source_x"], r["source_y"], r["source_z"])
        L = (r["room_sz_x"], r["room_sz_y"], r["room_sz_z"])
        delays = first_order_delays(mic, src, L, C_DE)
        m, _ = sf.read(str(MEAS / rel / "RIR/rir.wav"), dtype="float64")
        t, _ = sf.read(str(TWIN / rel / "RIR/twin.wav"), dtype="float64")
        em, et = echo_analysis(m, delays), echo_analysis(t, delays)
        wall = meta["rotation"]["nearest_wall"]
        flags = room_flags(meta["environment"]["env_id"])
        near_refl = flags[WALL_TO_SURFACE[wall]]
        row = {"rel": str(rel), "room": rel.parts[0], "mic": rel.parts[1], "array": rel.parts[1].split("_")[0],
               "source": rel.parts[2], "nearest_wall": wall, "near_wall_surface": WALL_TO_SURFACE[wall],
               "near_wall_reflective": near_refl, "tau_ms": em["tau_ms"], "group": "overlapping" if em["overlapping"] else "clean",
               "a_m": em["a"], "a_t": et["a"], "p_m": em["p_direct"], "te_m": em["t_echo"], "p_t": et["p_direct"], "te_t": et["t_echo"]}
        g1 = float(np.clip(et["a"] / em["a"], 0.1, 10.0)) if em["a"] > 0 else 1.0
        row["g_E1"] = g1
        row["g_E1_clipped"] = bool(et["a"] / max(em["a"], 1e-12) > 10 or et["a"] / max(em["a"], 1e-12) < 0.1)
        if row["group"] == "clean":
            edited["E1"][rel] = apply_gain(m, em["t_echo"], g1)
            edited["E1-fixed"][rel] = apply_gain(m, em["t_echo"], 10 ** (6 / 20))
            cc, off = control_center(em["t_echo"], em["p_direct"], delays)
            row["control_offset_ms"] = 1e3 * off
            edited["E1-control"][rel] = apply_gain(m, cc, g1)
            g2 = em["a"] / et["a"] if et["a"] > 0 else 1.0
            edited["E2"][rel] = apply_gain(t, et["t_echo"], g2)
            edited["E3"][rel] = apply_gain(t, et["t_echo"], 10 ** (-40 / 20))
            if em["tau_ms"] >= 1.0:
                # E4: direct pulse replaced by the aligned twin's, direct-peak value (sign included) matched
                shift = em["p_direct"] - et["p_direct"]
                ta = np.zeros(len(m))
                lo_o, lo_t = max(0, shift), max(0, -shift)
                k = min(len(m) - lo_o, len(t) - lo_t)
                ta[lo_o:lo_o + k] = t[lo_t:lo_t + k]
                ta *= m[em["p_direct"]] / ta[em["p_direct"]] if abs(ta[em["p_direct"]]) > 1e-12 else 0.0
                wd = window(len(m), em["p_direct"], half=DHALF)
                e4 = (1 - wd) * m + wd * ta
                edited["E4"][rel] = e4
                edited["E5"][rel] = apply_gain(e4, em["t_echo"], g1)
                row["E4_applied"] = True
        rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "rir_table.csv", index=False)
    for cond, ed in edited.items():
        base = TWIN if cond in CONDS_TWIN else MEAS
        root = TREES / cond
        if root.exists():
            shutil.rmtree(root)
        for mp in sorted(MEAS.rglob("rotated_metadata.json")):
            rel = mp.parent.relative_to(MEAS)
            d = root / rel
            (d / "RIR").mkdir(parents=True)
            shutil.copy2(mp, d / "rotated_metadata.json")
            if rel in ed:
                sf.write(str(d / "RIR/rir.wav"), peak_norm(ed[rel]).astype(np.float32), FS)
            else:
                src_wav = base / rel / "RIR" / ("twin.wav" if base == TWIN else "rir.wav")
                x, _ = sf.read(str(src_wav), dtype="float64")
                sf.write(str(d / "RIR/rir.wav"), peak_norm(x).astype(np.float32), FS)
        print(cond, "edited", len(ed), flush=True)
    print(df.group.value_counts().to_dict(), "E4 RIRs", int(df.get("E4_applied", pd.Series(dtype=bool)).fillna(False).sum()))


def part1_eval(conds, device):
    from scripts.eval_but import run

    EVALS.mkdir(parents=True, exist_ok=True)
    for ref in ("measured", "twin"):  # same protocol and model as phase 0: reuse its predictions
        d = EVALS / ref
        if not (d / "per_entry_preds.csv").is_file():
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PHASE0 / ref / "per_entry_preds.csv", d / "per_entry_preds.csv")
    for c in conds:
        od = EVALS / c
        if (od / "per_entry_preds.csv").is_file():
            continue
        run(config_path=CONFIG, checkpoint_path=CKPT, but_csv=None, dataset_root=TREES / c,
            speech_txt=REPO / "config/reie_validation_speech_quick.txt", noise_txt=REPO / "config/reie_train_noise.txt",
            clips_per_rir=20, seq_len=4.0, snr_range=(20.0, 20.0), noisy_proportion=1.0, out_dir=od,
            device_str=device, no_room_conditioning=False, estimate_rt60=False, batch_size=32, num_workers=4,
            seed=42, filter_to_film_volume_range=True, film_mode="normal", volume_mode="drop")


# ----------------------------------------------------------------------------------------- part 2
def npz_echo(path, c=C_SIM):
    d = np.load(path, allow_pickle=True)
    h = d["rir"].ravel().astype(np.float64)
    L = np.asarray(d["room_sz"], float).ravel()[:3]
    mic = np.asarray(d["pos_rcv"], float).reshape(-1, 3)[0]
    src = np.asarray(d["pos_src"], float).reshape(-1, 3)[0]
    delays = first_order_delays(mic, src, L, c)
    e = echo_analysis(h, delays)
    return h, delays, e


def part2a():
    test = [l.strip() for l in TEST_LIST.read_text().splitlines() if l.strip()]
    train = [l.strip() for l in TRAIN_LIST.read_text().splitlines() if l.strip()]
    rng = np.random.default_rng(0)
    train = list(rng.choice(train, 5000, replace=False))
    rows = []
    for split, lst in (("test", test), ("train", train)):
        for i, p in enumerate(lst):
            _, _, e = npz_echo(p)
            rows.append({"split": split, "path": p, "order": i, "tau_ms": e["tau_ms"], "a": e["a"],
                         "group": "overlapping" if e["overlapping"] else "clean"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "part2a_synthetic_echo.csv", index=False)
    print(df.groupby(["split", "group"]).a.describe())


def part2b(device):
    import torch
    import eval_ckpt as ev

    c = torch.load(str(SYN_CACHE), map_location="cpu")
    model, cfg, _, _ = ev.load_model(CKPT, device)
    x, r = c["input_ft"].float(), c["room_params"].float()[:, :7]
    a_gt = c["angle_class"].long().numpy()
    ang = np.empty(len(x), dtype=np.int64)
    rad = np.empty(len(x), dtype=np.int64)
    with torch.no_grad():
        for s in range(0, len(x), 32):
            o = model(x[s:s + 32].to(device), room_params=r[s:s + 32].to(device))
            ang[s:s + 32] = o[3].argmax(1).cpu().numpy()
            rad[s:s + 32] = o[4].argmax(1).cpu().numpy()
    # cache order = MyDataset order = test list sorted by basename (shuffle=False, one clip per RIR)
    test = [l.strip() for l in TEST_LIST.read_text().splitlines() if l.strip()]
    order = sorted(test, key=lambda p: Path(p).name)
    loc = pd.read_csv(CORPUS / "rir_localization.csv").set_index("rir_path")
    exp_cls = np.array([min(180, int(loc.loc[p, "angle_deg"])) for p in order])
    match = float((exp_cls == a_gt).mean())
    e = pd.read_csv(OUT / "part2a_synthetic_echo.csv")
    e = e[e.split == "test"].set_index("path")
    df = pd.DataFrame({"path": order, "pred": ang, "gt": a_gt, "pred_rad": rad, "gt_rad": c["radius_class"].long().numpy()})
    df = df.join(e[["a", "tau_ms", "group"]], on="path")
    df.to_csv(OUT / "part2b_preds.csv", index=False)
    print("cache-order label match:", match)
    (OUT / "part2b_meta.json").write_text(json.dumps({"label_match_fraction": match}))


def part2c_build():
    test = [l.strip() for l in TEST_LIST.read_text().splitlines() if l.strip()]
    loc = pd.read_csv(CORPUS / "rir_localization.csv").set_index("rir_path")
    chosen = []
    for p in test:
        h, delays, e = npz_echo(p)
        if not e["overlapping"]:
            chosen.append((p, h, delays, e))
        if len(chosen) == 1000:
            break
    root = OUT / "part2c"
    if root.exists():
        shutil.rmtree(root)
    lists, csv_rows = {}, []
    conds = {"ref": None, "m6": -6, "m12": -12, "m40": -40, "control_m40": "ctrl"}
    for name, gdb in conds.items():
        paths = []
        for p, h, delays, e in chosen:
            if name == "ref":
                paths.append(p)
                continue
            d = dict(np.load(p, allow_pickle=True))
            if gdb == "ctrl":
                cc, _ = control_center(e["t_echo"], e["p_direct"], delays)
                hh = apply_gain(h, cc, 10 ** (-40 / 20))
            else:
                hh = apply_gain(h, e["t_echo"], 10 ** (gdb / 20))
            d["rir"] = hh.astype(np.float32).reshape(d["rir"].shape)
            q = root / name / Path(p).name
            q.parent.mkdir(parents=True, exist_ok=True)
            np.savez(q, **d)
            paths.append(str(q))
            csv_rows.append({"rir_path": str(q), "angle_deg": loc.loc[p, "angle_deg"], "radius_m": loc.loc[p, "radius_m"]})
        lists[name] = root / f"{name}.txt"
        lists[name].parent.mkdir(parents=True, exist_ok=True)
        lists[name].write_text("\n".join(paths) + "\n")
    loc_all = pd.concat([loc.reset_index(), pd.DataFrame(csv_rows)])
    loc_all.to_csv(root / "localization_with_edits.csv", index=False)
    pd.DataFrame([{"path": p, "tau_ms": e["tau_ms"], "a": e["a"]} for p, _, _, e in chosen]).to_csv(root / "chosen.csv", index=False)
    print("chosen", len(chosen), "from first", test.index(chosen[-1][0]) + 1, "test RIRs")


def part2c_eval(device):
    import toml
    import torch
    import eval_ckpt as ev
    from scripts.eval_audio_vs_film import _build_eval_dataloader
    from trainer_inferencer.utils import initialize_module

    root = OUT / "part2c"
    cfg = toml.load(CONFIG)
    cfg["dataloader"]["args"]["localization_csv"] = str(root / "localization_with_edits.csv")
    dl = cfg["dataloader"]["args"]
    model, _, _, _ = ev.load_model(CKPT, device)
    tf = initialize_module(cfg["acoustic"]["path"], cfg["acoustic"]["args"])
    # check: the extracted lists reproduce the cached round-2 test inputs (first 16 clips of the full test set)
    c = torch.load(str(SYN_CACHE), map_location="cpu")
    full, _ = _build_eval_dataloader(cfg, snr_range=[5, 20], rir_pathlist=str(TEST_LIST),
                                     src_pathlist=str(C2 / "reie_test_speech_heldout_c2.txt"),
                                     noise_pathlist=str(C2 / "reie_test_noise_heldout_c2.txt"),
                                     batchsize=16, seed=int(dl["seeds"][2]), seq_len=float(dl["seq_lenlist"][2]), num_workers=0)
    b0 = next(iter(full))
    x0 = tf.preprocess(tf.stft(b0[0], output_type="complex")).float()
    diff = float((x0 - c["input_ft"][:16].float()).abs().max())
    (root / "c2_cache_check.json").write_text(json.dumps({"max_abs_diff_first16_input_ft": diff}))
    print("c2 lists vs cache, max |diff| of first 16 inputs:", diff, flush=True)
    del c
    res = {}
    for name in ("ref", "m6", "m12", "m40", "control_m40"):
        loader, _ = _build_eval_dataloader(cfg, snr_range=[5, 20], rir_pathlist=str(root / f"{name}.txt"),
                                           src_pathlist=str(C2 / "reie_test_speech_heldout_c2.txt"),
                                           noise_pathlist=str(C2 / "reie_test_noise_heldout_c2.txt"),
                                           batchsize=16, seed=int(dl["seeds"][2]), seq_len=float(dl["seq_lenlist"][2]),
                                           num_workers=2)
        rows = []
        with torch.no_grad():
            for b in loader:
                noisy, rp = b[0].to(device), b[7].to(device)
                o = model(tf.preprocess(tf.stft(noisy, output_type="complex")), room_params=rp)
                for i in range(len(noisy)):
                    rows.append({"rir_path": b[4][i], "pred": int(o[3][i].argmax()), "gt": int(b[5][i]),
                                 "pred_rad": int(o[4][i].argmax()), "gt_rad": int(b[6][i]), "src": b[3][i]})
        pd.DataFrame(rows).to_csv(root / f"preds_{name}.csv", index=False)
        print(name, len(rows), flush=True)


# ----------------------------------------------------------------------------------------- report
def edge(x):
    x = np.asarray(x, float)
    return float(((x <= 10) | (x >= 170)).mean()) if len(x) else float("nan")


def fold(p, g):
    return np.minimum(np.abs(p - g), np.abs(p - (180 - g)))


def metr(df):
    """df: per-clip rows with pred_angle_deg, gt_angle_deg, pred_radius_m, gt_radius_m, rir_path."""
    if len(df) == 0:
        return {}
    g = df.groupby("rir_path").agg(pa=("pred_angle_deg", "median"), ga=("gt_angle_deg", "first"))
    r = np.corrcoef(g.pa, g.ga)[0, 1] if len(g) > 2 and g.pa.std() > 0 else float("nan")
    return {"n_rirs": len(g), "raw_clip": float((df.pred_angle_deg - df.gt_angle_deg).abs().mean()),
            "raw_rir": float((g.pa - g.ga).abs().mean()), "fold_clip": float(fold(df.pred_angle_deg, df.gt_angle_deg).mean()),
            "fold_rir": float(fold(g.pa, g.ga).mean()), "dist_clip": float((df.pred_radius_m - df.gt_radius_m).abs().mean()),
            "edge": edge(g.pa), "edge_true": edge(g.ga), "corr": float(r)}


def load_cond(name):
    import eval_ckpt as ev
    df = ev.load_preds(EVALS / name / "per_entry_preds.csv")
    df["rel"] = df["room"] + "/" + df["mic"] + "/" + df["source"]
    return df


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORT.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(OUT / "rir_table.csv").set_index("rel")
    conds = ["measured", "E1", "E1-fixed", "E1-control", "E4", "E5", "twin", "E2", "E3"]
    preds = {c: load_cond(c).join(tab[["group", "near_wall_reflective", "tau_ms"]], on="rel") for c in conds}
    lines = []
    allm = {}
    for c in conds:
        d = preds[c]
        for grp in ("clean", "overlapping"):
            for sub, mask in (("all", d.group == grp), ("without S8", (d.group == grp) & (d.source != "S8"))):
                allm[(c, grp, sub)] = metr(d[mask])
    # E4/E5 only edit tau >= 1 ms clean RIRs: also report that subset against measured
    e4sub = lambda d: d[(d.group == "clean") & (d.tau_ms >= 1.0) & (d.source != "S8")]
    for c in ("measured", "E1", "E4", "E5", "twin"):
        allm[(c, "clean tau>=1ms", "without S8")] = metr(e4sub(preds[c]))

    def trow(c, grp, sub):
        m = allm[(c, grp, sub)]
        return (f"| {c} | {grp} | {sub} | {m['n_rirs']} | {m['raw_clip']:.1f} | {m['raw_rir']:.1f} | {m['fold_clip']:.1f} | "
                f"{m['fold_rir']:.1f} | {m['dist_clip']:.3f} | {m['edge']:.2f} | {m['corr']:+.2f} |")

    hdr = ("| condition | group | subset | n RIRs | raw clip | raw RIR | folded clip | folded RIR | dist clip (m) | edge | r(angle) |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|")
    part1 = [hdr] + [trow(c, g, s) for c in conds for g in ("clean", "overlapping") for s in ("all", "without S8")]
    part1_e4 = [hdr] + [trow(c, "clean tau>=1ms", "without S8") for c in ("measured", "E1", "E4", "E5", "twin")]

    # per source and near-wall type, clean group, without S8 for the reflective/absorbent split
    src_rows = ["| condition | " + " | ".join(f"{s} raw / edge" for s in ["S0", "S1", "S2", "S3", "S6", "S7", "S8"]) + " |",
                "|---|" + "---|" * 7]
    nw_rows = ["| condition | near wall reflective: n / raw clip / edge | near wall absorbent: n / raw clip / edge |", "|---|---|---|"]
    for c in conds:
        d = preds[c][preds[c].group == "clean"]
        cells = []
        for s in ["S0", "S1", "S2", "S3", "S6", "S7", "S8"]:
            m = metr(d[d.source == s])
            cells.append(f"{m.get('raw_clip', float('nan')):.1f} / {m.get('edge', float('nan')):.2f}")
        src_rows.append(f"| {c} | " + " | ".join(cells) + " |")
        dn = d[d.source != "S8"]
        mr, ma = metr(dn[dn.near_wall_reflective == 1]), metr(dn[dn.near_wall_reflective == 0])
        nw_rows.append(f"| {c} | {mr['n_rirs']} / {mr['raw_clip']:.1f} / {mr['edge']:.2f} | {ma['n_rirs']} / {ma['raw_clip']:.1f} / {ma['edge']:.2f} |")

    # echo level distributions
    cl = tab[tab.group == "clean"].copy()
    cl["ratio"] = cl.a_m / cl.a_t
    q = lambda s: f"{s.median():.3f} [{s.quantile(.25):.3f}, {s.quantile(.75):.3f}]"
    dist_rows = ["| subset | n | a_m median [q25, q75] | a_t | a_m / a_t |", "|---|---|---|---|---|"]
    for name, s in (("clean, all", cl), ("clean, near wall reflective", cl[cl.near_wall_reflective == 1]),
                    ("clean, near wall absorbent", cl[cl.near_wall_reflective == 0])):
        dist_rows.append(f"| {name} | {len(s)} | {q(s.a_m)} | {q(s.a_t)} | {q(s.ratio)} |")
    tau_txt = (f"tau (ms), all 748: median {tab.tau_ms.median():.2f}, q25 {tab.tau_ms.quantile(.25):.2f}, q75 "
               f"{tab.tau_ms.quantile(.75):.2f}, min {tab.tau_ms.min():.2f}, max {tab.tau_ms.max():.2f}; clean "
               f"{(tab.group == 'clean').sum()}, overlapping {(tab.group == 'overlapping').sum()} "
               f"(tau < 0.6 ms: {(tab.tau_ms < 0.6).sum()}); E1 gain clipped at +-20 dB for {int(cl.g_E1_clipped.sum())} clean RIRs.")
    wall_rows = tab.groupby(["array", "nearest_wall", "near_wall_surface"]).size().reset_index(name="n")
    wall_txt = "; ".join(f"{r.array}: nearest wall {r.nearest_wall} = original {r.near_wall_surface} wall (room-code digit "
                         f"{SURFACE_ORDER.index(r.near_wall_surface) + 1} of 6), {r.n} RIRs" for r in wall_rows.itertuples())

    # part 2a
    s2 = pd.read_csv(OUT / "part2a_synthetic_echo.csv")
    sets = {"train (clean)": s2[(s2.split == "train") & (s2.group == "clean")].a,
            "test (clean)": s2[(s2.split == "test") & (s2.group == "clean")].a,
            "measured dEchorate (clean)": cl.a_m, "twin (clean)": cl.a_t}
    plt.figure(figsize=(7, 4))
    bins = np.logspace(-3, 0.5, 60)
    for k, v in sets.items():
        plt.hist(np.clip(v, 1e-3, 3), bins=bins, histtype="step", density=True, label=f"{k} (n={len(v)})")
    plt.xscale("log"); plt.xlabel("near-wall echo level a = |h(t_e)| / |h(t_direct)|"); plt.ylabel("density")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(REPORT / "part2a_echo_level_hist.png", dpi=120); plt.close()
    pct = [1, 5, 25, 50, 75, 95, 99]
    p2a = ["| set | n | " + " | ".join(f"p{p}" for p in pct) + " |", "|---|---|" + "---|" * len(pct)]
    for k, v in sets.items():
        p2a.append(f"| {k} | {len(v)} | " + " | ".join(f"{np.percentile(v, p):.3f}" for p in pct) + " |")
    tr = sets["train (clean)"]
    p1, p5 = np.percentile(tr, 1), np.percentile(tr, 5)
    share = f"measured clean RIRs below the training 1st percentile ({p1:.3f}): {(cl.a_m < p1).mean():.2f}; below the 5th ({p5:.3f}): {(cl.a_m < p5).mean():.2f}"
    tr_all = s2[s2.split == "train"].a
    share += f". (All training RIRs incl. overlapping: p1 {np.percentile(tr_all, 1):.3f}, p5 {np.percentile(tr_all, 5):.3f}.)"

    # part 2b
    b = pd.read_csv(OUT / "part2b_preds.csv").rename(columns={"gt": "gt_a", "pred": "pred_a"})
    lm = json.loads((OUT / "part2b_meta.json").read_text())["label_match_fraction"]
    p2b = []
    for key, lab in (("a", "echo level a"), ("tau_ms", "delay tau (ms)")):
        b["bin"] = pd.qcut(b[key], 5)
        p2b += [f"\nBinned by {lab} (5 quantile bins, all 5000 test RIRs, one clip each):\n",
                "| bin | n | raw MAE | folded MAE | edge (pred) | edge (true angles, base rate) |", "|---|---|---|---|---|---|"]
        for iv, gg in b.groupby("bin", observed=True):
            p2b.append(f"| {iv} | {len(gg)} | {(gg.pred_a - gg.gt_a).abs().mean():.1f} | {fold(gg.pred_a, gg.gt_a).mean():.1f} | "
                       f"{edge(gg.pred_a):.2f} | {edge(gg.gt_a):.2f} |")

    # part 2c
    r2c = {}
    for n in ("ref", "m6", "m12", "m40", "control_m40"):
        d = pd.read_csv(OUT / f"part2c/preds_{n}.csv").rename(columns={"gt": "gt_a", "pred": "pred_a"})
        r2c[n] = {"n": len(d), "raw": float((d.pred_a - d.gt_a).abs().mean()), "fold": float(fold(d.pred_a, d.gt_a).mean()),
                  "dist": float((d.pred_rad - d.gt_rad).abs().mean() * 0.25), "edge": edge(d.pred_a), "edge_true": edge(d.gt_a),
                  "corr": float(np.corrcoef(d.pred_a, d.gt_a)[0, 1])}
    lab2c = {"ref": "unedited (reference)", "m6": "echo −6 dB", "m12": "echo −12 dB", "m40": "echo −40 dB",
             "control_m40": "control: −40 dB on shifted window"}
    p2c = ["| condition | n | raw MAE | folded MAE | dist MAE (m) | edge | edge base rate | r(angle) |", "|---|---|---|---|---|---|---|---|"]
    for n, m in r2c.items():
        p2c.append(f"| {lab2c[n]} | {m['n']} | {m['raw']:.1f} | {m['fold']:.1f} | {m['dist']:.3f} | {m['edge']:.2f} | {m['edge_true']:.2f} | {m['corr']:+.2f} |")

    # verdict (clean group, without S8)
    E = lambda c: allm[(c, "clean", "without S8")]["edge"]
    v = {"1_E3_edge_ge_0.40": (E("E3"), E("E3") >= 0.40),
         "2_E1_edge_le_half_measured": (E("E1"), E("E1") <= 0.5 * E("measured"), E("measured")),
         "3_E1control_within_0.10_of_measured": (E("E1-control"), abs(E("E1-control") - E("measured")) <= 0.10),
         "4a_2c_m40_edge_ge_0.40": (r2c["m40"]["edge"], r2c["m40"]["edge"] >= 0.40),
         "4b_2c_ref_near_base_rate": (r2c["ref"]["edge"], r2c["ref"]["edge_true"]),
         "4c_2c_control_within_0.10_of_ref": (r2c["control_m40"]["edge"], abs(r2c["control_m40"]["edge"] - r2c["ref"]["edge"]) <= 0.10)}
    confirmed = v["1_E3_edge_ge_0.40"][1] and v["2_E1_edge_le_half_measured"][1] and v["3_E1control_within_0.10_of_measured"][1] \
        and v["4a_2c_m40_edge_ge_0.40"][1] and v["4c_2c_control_within_0.10_of_ref"][1] \
        and abs(r2c["ref"]["edge"] - r2c["ref"]["edge_true"]) <= 0.05
    refuted = E("E3") < 0.15 and r2c["m40"]["edge"] < 0.15
    verdict = "CONFIRMED" if confirmed else ("REFUTED" if refuted else "PARTIAL")
    out = {"verdict": verdict, "criteria": {k: [float(x) if not isinstance(x, bool) else x for x in val] for k, val in v.items()},
           "part2c": r2c, "part1": {f"{k[0]}|{k[1]}|{k[2]}": m for k, m in allm.items()}}
    (REPORT / "results.json").write_text(json.dumps(out, indent=2, default=float))
    (OUT / "report_tables.md").write_text("\n".join(
        ["## Part 1 table", *part1, "", "### E4/E5 subset (clean, tau >= 1 ms, without S8)", *part1_e4,
         "", "### Per source (clean group; raw clip / edge)", *src_rows, "", "### Near wall reflective vs absorbent (clean, without S8)", *nw_rows,
         "", "### Echo levels (clean group)", *dist_rows, "", tau_txt, "", "Near wall per array: " + wall_txt,
         "", "## Part 2a", *p2a, "", share, "", "## Part 2b", f"(cache order check: {lm:.4f} of cached angle labels equal the labels of the basename-sorted test list)", *p2b,
         "", "## Part 2c", *p2c, "", "## Verdict inputs", json.dumps(out["criteria"], indent=1), f"VERDICT: {verdict}"]))
    print((OUT / "report_tables.md").read_text())


def spotcheck():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tab = pd.read_csv(OUT / "rir_table.csv")
    cl = tab[(tab.group == "clean") & (tab.tau_ms >= 1.0)].sort_values("rel")
    pick = cl.iloc[len(cl) // 2]
    fams = [("E1", MEAS, "rir.wav"), ("E1-control", MEAS, "rir.wav"), ("E3", TWIN, "twin.wav"), ("E5", MEAS, "rir.wav")]
    fig, ax = plt.subplots(len(fams) + 1, 1, figsize=(8, 12))
    for a, (c, base, fn) in zip(ax, fams):
        x, _ = sf.read(str(base / pick.rel / "RIR" / fn))
        y, _ = sf.read(str(TREES / c / pick.rel / "RIR/rir.wav"))
        p = int(np.argmax(np.abs(x)))
        sl = slice(max(0, p - 16), p + 160)
        t = (np.arange(len(x))[sl] - p) / FS * 1e3
        a.plot(t, peak_norm(x)[sl], label="before", lw=1)
        a.plot(t, y[sl] * (1 if c != "E3" else 1), label="after", lw=1, alpha=.8)
        a.axvline(pick.tau_ms, color="k", ls=":", lw=.8)
        a.set_title(f"{c}  {pick.rel}  tau={pick.tau_ms:.2f} ms", fontsize=9); a.legend(fontsize=7)
    # 2c spot check
    ch = pd.read_csv(OUT / "part2c/chosen.csv").iloc[0]
    x = np.load(ch.path)["rir"].ravel(); y = np.load(OUT / "part2c/m40" / Path(ch.path).name)["rir"].ravel()
    p = int(np.argmax(np.abs(x))); sl = slice(max(0, p - 16), p + 160); t = (np.arange(len(x))[sl] - p) / FS * 1e3
    ax[-1].plot(t, x[sl] / abs(x[p]), label="before", lw=1); ax[-1].plot(t, y[sl] / abs(x[p]), label="after (-40 dB)", lw=1, alpha=.8)
    ax[-1].axvline(ch.tau_ms, color="k", ls=":", lw=.8); ax[-1].set_title(f"2c  {Path(ch.path).name}  tau={ch.tau_ms:.2f} ms", fontsize=9)
    ax[-1].legend(fontsize=7); ax[-1].set_xlabel("ms after the direct peak")
    plt.tight_layout(); plt.savefig(REPORT / "spotcheck_first10ms.png", dpi=110); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--conds", nargs="*", default=CONDS_MEAS + CONDS_TWIN)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"part1-build": part1_build, "part2a": part2a, "part2c-build": part2c_build, "report": report, "spotcheck": spotcheck}.get(
        a.cmd, lambda: None)()
    if a.cmd == "part1-eval":
        part1_eval(a.conds, a.device)
    elif a.cmd == "part2b":
        part2b(a.device)
    elif a.cmd == "part2c-eval":
        part2c_eval(a.device)


if __name__ == "__main__":
    main()
