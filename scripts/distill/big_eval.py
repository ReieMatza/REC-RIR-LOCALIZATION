#!/usr/bin/env python3
"""D-big / L-big evaluation (EXPERIMENTS_DISTILL_BIG.md section 5). Per checkpoint, into <out>/:
  meas_normal     measured dEchorate A0/A1 without S8 (660 RIRs), dEchorate protocol (20 clips/RIR, SNR 20 dB,
                  seed 42, validation speech quick, train noise): T1, T2, T3 metrics (+ G1 memorisation: the G1
                  training pairs' RIRs, measured)
  meas_arrayswap  the same with metadata swapped between arrays (A0_Mk <-> A1_M(k+5)): raw on T1-T3
  twin            the student on the twin (`rir_target`) of the aligned T1-T3 pairs (394), same protocol
  G2, G3          measured training pairs of G2 (arrays 2-5) and G3 (BUT), 5 clips per RIR (memorisation check)
  gap             L_KL, L_emb, L_trunk vs the locked model on the twin, aligned T1-T3 pairs, 4 clips per pair
                  (PairDataset fixed_pair, seed 42, SNR 20 dB, validation speech quick, train noise)
  synth           first 1000 clips of the cached C2 synthetic test set; all 5000 at the last step
Commands: one --arm A --ckpt P --out DIR [--full];  watch --arm A --run DIR
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONFIG, LOCKED, PROJECT, TRAIN_NOISE, VAL_SPEECH, PairDataset, Taps, collate, features, transform  # noqa
from eval_distill import git_push, kl, load, status_line, synth  # noqa: E402
from big_data import EXP, TREES  # noqa: E402
from big_metrics import TEST_SETS, group_metrics, load_preds, block, test_metrics  # noqa: E402

REPORT_EVALS = PROJECT / "reports/distill-big/evals"
STATUS = PROJECT / "reports/twin-adapt/STATUS.md"
TOTAL = 7500


def dech(ckpt, tree, out, fm, dev, clips=20):
    from scripts.eval_but import run
    if not (out / "per_entry_preds.csv").is_file():
        run(config_path=CONFIG, checkpoint_path=Path(ckpt), but_csv=None, dataset_root=tree, speech_txt=VAL_SPEECH,
            noise_txt=TRAIN_NOISE, clips_per_rir=clips, seq_len=4.0, snr_range=(20.0, 20.0), noisy_proportion=1.0,
            out_dir=out, device_str=dev, no_room_conditioning=False, estimate_rt60=False, batch_size=16,
            num_workers=2, seed=42, filter_to_film_volume_range=True, film_mode=fm, volume_mode="drop")
    return out / "per_entry_preds.csv"


def gap(arm, ckpt, dev, clips_per_pair=4, batch=4):
    tf = transform()
    sg = torch.load(EXP / "sigma.pt")
    sd, sc = (sg["sigma_d"] + 1e-6).to(dev), (sg["sigma_c"] + 1e-6).to(dev)
    t, s = load("L", LOCKED, dev), load("L", ckpt, dev)
    tt, st = Taps(t), Taps(s)
    pairs = pd.read_csv(EXP / "pairs_test_aligned.csv").sort_values("name").reset_index(drop=True)
    ds = PairDataset(pairs, VAL_SPEECH, TRAIN_NOISE, snr_range=(20.0, 20.0), seed=42,
                     length=len(pairs) * clips_per_pair, fixed_pair=True)
    rows = []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            ks = list(range(i, min(i + batch, len(ds))))
            xt, xs, rp, _, _, _ = collate([ds[j] for j in ks])
            rp = rp.to(dev)
            ot = t(features(tf, xt.to(dev)), room_params=rp)
            os_ = s(features(tf, xs.to(dev)), room_params=rp)
            ka, kr = kl(ot[3], os_[3]).tolist(), kl(ot[4], os_[4]).tolist()
            em = (((st.z - tt.z) / sd) ** 2).mean(1).tolist()
            tr = ((st.H - tt.H).abs() / sc).mean((1, 2, 3)).tolist()
            for n, j in enumerate(ks):
                rows.append({"test": pairs.test.iloc[j % len(pairs)], "kl": ka[n] + kr[n], "emb": em[n], "trunk": tr[n]})
    df = pd.DataFrame(rows)
    out = {tname: {k: float(v[k].mean()) for k in ("kl", "emb", "trunk")} for tname, v in df.groupby("test")}
    out.update(n_clips=len(ds), clips_per_pair=clips_per_pair)
    return out


def g1_memo(csv):
    df = load_preds(csv)
    g1 = pd.read_csv(EXP / "pairs_train.csv")
    rels = set(g1[g1.group == "G1"].rel)
    m = df[(df.room + "/" + df.mic + "/" + df.source).isin(rels)]
    b = block(m)
    return {k: v for k, v in b.items() if not k.startswith("const_")}


def evaluate(arm, ckpt, out: Path, dev, full=False):
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    res.update(arm=arm, ckpt=str(ckpt))
    save = lambda: rp.write_text(json.dumps(res, indent=1, default=float))  # noqa: E731
    if "meas_normal" not in res:
        c = dech(ckpt, TREES / "meas_arr01_noS8", out / "meas_normal", "normal", dev)
        res["meas_normal"] = test_metrics(c)
        res["G1_memo"] = g1_memo(c)
        save()
    if "meas_arrayswap" not in res:
        res["meas_arrayswap"] = test_metrics(dech(ckpt, TREES / "meas_arr01_noS8", out / "meas_arrayswap", "arrayswap", dev), refs=False)
        save()
    if "twin" not in res:
        res["twin"] = test_metrics(dech(ckpt, TREES / "target_T", out / "twin_target_T", "normal", dev), refs=False)
        save()
    for g in ("G2", "G3"):
        if f"{g}_memo" not in res:
            res[f"{g}_memo"] = group_metrics(dech(ckpt, TREES / f"meas_{g}", out / f"meas_{g}", "normal", dev, clips=5))
            save()
    if "gap" not in res:
        res["gap"] = gap(arm, ckpt, dev)
        save()
    if "synth_1000" not in res:
        res["synth_1000"] = synth("L", ckpt, dev, 1000)
        save()
    if full and "synth_5000" not in res:
        res["synth_5000"] = synth("L", ckpt, dev, 5000)
        save()
    return res


def summary(res):
    s = {}
    for t in TEST_SETS:
        n, w, tw = res["meas_normal"][t], res["meas_arrayswap"][t], res["twin"][t]
        s[t] = {"raw": n["raw_mae_deg"], "raw_rir_median": n["raw_mae_deg_rir_median"], "fold": n["fold_mae_deg"],
                "dist": n["dist_mae_m"], "edge": n["edge_fraction"], "r_angle": n["corr_angle"],
                "r_dist": n["corr_dist"], "pair_order_acc": n["pair_order_acc"], "within_mic_r": n["within_mic_r"],
                "within_mic_r_clip": n["within_mic_r_clip"], "arrayswap_raw": w["raw_mae_deg"],
                "global_const_raw": n["global_const_raw"], "oracle_const_raw": n["oracle_const_raw"],
                "trainsrc_const_raw": n.get("trainsrc_const_raw"), "twin_raw": tw["raw_mae_deg"],
                "twin_pair_order_acc": tw["pair_order_acc"], "twin_within_mic_r": tw["within_mic_r"],
                "gap_kl": res["gap"][t]["kl"], "gap_emb": res["gap"][t]["emb"], "gap_trunk": res["gap"][t]["trunk"],
                "n_rirs": n["n_rirs"]}
    s["G1_memo_raw"] = res["G1_memo"]["raw_mae_deg"]
    s["G2_memo_raw"] = res["G2_memo"]["raw_mae_deg"]
    s["G3_memo_raw"] = res["G3_memo"]["raw_mae_deg"]
    s["synth_1000"] = res["synth_1000"]["angle_mae_deg"]
    s["synth_5000"] = res.get("synth_5000", {}).get("angle_mae_deg")
    return s


def fmt(arm, step, s, locked):
    f = lambda t: (f"{t} raw {s[t]['raw']:.1f}, edge {s[t]['edge']:.2f}, order {s[t]['pair_order_acc']:.2f}, "  # noqa
                   f"within-mic r {s[t]['within_mic_r']:+.2f}, arrays swapped {s[t]['arrayswap_raw']:.1f}")
    return f"Distill-big {arm} step {step}: {f('T3')}; {f('T1')}; synthetic guard {s['synth_1000']:.2f} deg (locked {locked:.2f})."


def watch(arm, run_dir: Path, dev):
    s0 = EXP / "step0" / "results.json"
    while not s0.exists() or "synth_1000" not in json.loads(s0.read_text()):
        time.sleep(60)
    locked = json.loads(s0.read_text())["synth_1000"]["angle_mae_deg"]
    ended = lambda: any((run_dir / f).exists() for f in ("DONE", "FAILED", "STOP"))  # noqa: E731
    over, done, last = [], set(), None
    while True:
        cks = sorted(run_dir.glob("ckpt/step*.tar"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
        todo = [p for p in cks if p.name not in done]
        if not todo:
            if ended():
                break
            time.sleep(60)
            continue
        ck = todo[0]
        step = int(re.findall(r"\d+", ck.name)[0])
        res = evaluate(arm, ck, run_dir / "evals" / f"step{step}", dev, full=(step == TOTAL))
        s = summary(res)
        REPORT_EVALS.mkdir(parents=True, exist_ok=True)
        jp = REPORT_EVALS / f"{arm}_step{step}.json"
        jp.write_text(json.dumps({"arm": arm, "step": step, "ckpt": str(ck), **s}, indent=1, default=float))
        status_line(fmt(arm, step, s, locked))
        over.append(s["synth_1000"] > locked + 5.0)
        if len(over) >= 2 and over[-1] and over[-2] and step < TOTAL and not (run_dir / "STOP").exists():
            (run_dir / "STOP").write_text(f"synthetic guard > locked + 5 deg at two consecutive checkpoints (step {step})\n")
            status_line(f"Distill-big {arm}: STOPPED at step {step} (synthetic guard rule); arm failed.")
        git_push([STATUS, jp], f"distill-big: {arm} step {step} evaluated")
        done.add(ck.name)
        last = (ck, step)
    if last is not None and last[1] != TOTAL:
        evaluate(arm, last[0], run_dir / "evals" / f"step{last[1]}", dev, full=True)
    status_line(f"Distill-big {arm}: all checkpoints evaluated (last step {last[1] if last else 'none'}).")
    git_push([STATUS], f"distill-big: {arm} evaluations done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["one", "watch"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ckpt", default=str(LOCKED))
    ap.add_argument("--out")
    ap.add_argument("--run")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if a.cmd == "one":
        res = evaluate(a.arm, Path(a.ckpt), Path(a.out), a.device, a.full)
        print(json.dumps(summary(res), indent=1, default=float))
    else:
        watch(a.arm, Path(a.run), a.device)


if __name__ == "__main__":
    main()
