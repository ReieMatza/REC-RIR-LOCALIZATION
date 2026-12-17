#!/usr/bin/env python3
"""ID-distill E1 (EXPERIMENTS_ID_DISTILL.md, stage 4 with amendments B1 and B4): queue, evaluation, unit table, fixed verdicts.

  refs    per fold <EXP>/e1/f<k>/step0/results.json without training: locked model on the measured held-out ID RIRs (stage 1c.2 predictions,
          clamped metadata), locked model on their HT twins (stage 1b predictions; ceiling), training-source constant, synthetic guard
  queue   12 single-GPU runs, one at a time per GPU (E1_GPUS, default "0 1"; one thread per GPU takes the next run from one shared list),
          D and L of fold 1, then fold 2, ...; an interrupted run folder is moved to _interrupted/ and rerun from the start;
          evaluation (2 500 and 5 000) runs in the background on the same GPU while the next run trains
  tables  reports/id-distill/e1_interim.md, e1/unit_table.csv, e1/verdicts.json

Choices fixed before any result: errors in the verdicts are clip-level means (as the unit table of the cross-validation); "positions" are
room x microphone positions, as in the cross-validation's order accuracy; the constant is compared on the RIRs whose position has one.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts/distill", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
from stage3 import EXP, FOLDS, TREES  # noqa: E402

E1, REP, PY = EXP / "e1", REPO / "reports/id-distill", sys.executable
ARMS, UNITS, STEPS, EVERY = ("D", "L"), ("A0", "A1"), 5000, 2500


def folds():
    return json.loads(FOLDS.read_text())["folds"]


# ------------------------------------------------------------------------------------------------------- evaluation
def const(df, k):
    """Training-source constant: median training label at the same room x microphone; None where no training pair is there."""
    from big_metrics import _rir
    tr = pd.read_csv(E1 / f"f{k}/pairs_train.csv"); tr["pos"] = tr.room + "/" + tr.mic
    g = _rir(df).join(tr.groupby("pos").agg(ca=("angle_deg", "median"), cr=("radius_m", "median")), on="pos")
    g["array"], ok, out = g.mic.str[:2], g.ca.notna(), {}
    for u in (*UNITS, "pooled"):
        s = g[ok & ((g.array == u) | (u == "pooled"))]
        d = df[df.rir_path.isin(s.index)]
        out[u] = {"raw_mae_deg": float((s.ca - s.t).abs().mean()), "dist_mae_m": float((s.cr - s.tr).abs().mean()), "n_rirs": len(s),
                  "n_rirs_without_constant": int((~ok & ((g.array == u) | (u == "pooled"))).sum()),
                  "model_raw_on_these": float((d.pred_angle_deg - d.gt_angle_deg).abs().mean())}
    return out


def heldout_preds(csv, f):
    from scripts.twin_adapt.eval_ckpt import load_preds
    d = load_preds(csv)
    d = d[d.source.isin(f["heldout"])]
    assert set(d.array) == set(UNITS) and d.rir_path.nunique() == sum(f["test_rirs"].values()) and (d.groupby("rir_path").size() == 20).all()
    return d


def evaluate(k, arm, ckpt, out, dev="cuda:0"):
    from big_eval import dech
    from cv_eval import plain, unit_metrics
    from eval_distill import synth
    from scripts.twin_adapt.eval_ckpt import load_preds
    f = next(x for x in folds() if x["fold"] == k)
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    r = json.loads(rp.read_text()) if rp.exists() else {}
    r.update(arm=arm, fold=k, heldout_sources=f["heldout"], train_sources=f["train"], ckpt=str(ckpt))
    save = lambda: rp.write_text(json.dumps(r, indent=1, default=float))  # noqa: E731
    if "heldout" not in r:
        d = heldout_preds(dech(ckpt, TREES / f"f{k}/heldout", out / "heldout", "normal", dev), f)
        r["heldout"], r["trainsrc_const"] = unit_metrics(d), const(d, k); save()
    if "arrayswap" not in r:
        r["arrayswap"] = unit_metrics(load_preds(dech(ckpt, TREES / f"f{k}/heldout_swap", out / "arrayswap", "arrayswap", dev))); save()
    if "train_memo" not in r:
        r["train_memo"] = plain(load_preds(dech(ckpt, TREES / f"f{k}/train", out / "train", "normal", dev, clips=5))); save()
    if "synth_1000" not in r:
        r["synth_1000"] = synth("L", ckpt, dev, 1000); save()
    return r


def refs(dev="cuda:0"):
    from common import LOCKED
    from cv_eval import unit_metrics
    from eval_distill import synth
    g = synth("L", LOCKED, dev, 1000)
    for f in folds():
        k = f["fold"]
        m = heldout_preds(EXP / "stage1c/eval_meas_clamped/per_entry_preds.csv", f); t = heldout_preds(EXP / "stage1b/eval_HT/per_entry_preds.csv", f)
        r = dict(arm="locked", fold=k, heldout_sources=f["heldout"], heldout=unit_metrics(m), teacher_twin=unit_metrics(t), trainsrc_const=const(m, k), synth_1000=g)
        o = E1 / f"f{k}/step0"; o.mkdir(parents=True, exist_ok=True); (o / "results.json").write_text(json.dumps(r, indent=1, default=float))
        # swap tree: held-out positions whose matching microphone of the other array is in the test set
        src = TREES / f"f{k}/heldout"; rel = [p.parent.relative_to(src) for p in src.rglob("rotated_metadata.json")]
        have = {p.parts[:2] for p in rel}
        don = lambda q: (q[0], f"A1_M{int(q[1][-2:]) + 5:02d}" if q[1].startswith("A0") else f"A0_M{int(q[1][-2:]) - 5:02d}")  # noqa: E731
        n = 0
        for p in rel:
            if don(p.parts[:2]) in have:
                q = TREES / f"f{k}/heldout_swap" / p; q.mkdir(parents=True, exist_ok=True); shutil.copyfile(src / p / "rotated_metadata.json", q / "rotated_metadata.json"); n += 1
                if not (q / "RIR").exists():
                    os.symlink((src / p / "RIR").resolve(), q / "RIR")
        c = r["trainsrc_const"]
        print(f"f{k} {'+'.join(f['heldout'])} guard {g['angle_mae_deg']:.2f} swap RIRs {n}/{len(rel)} | " + " | ".join(
            f"{u} locked r {r['heldout'][u]['within_mic_r']:+.2f} raw {r['heldout'][u]['raw_mae_deg']:.1f}; twin r {r['teacher_twin'][u]['within_mic_r']:+.2f} raw {r['teacher_twin'][u]['raw_mae_deg']:.1f}; "
            f"const {c[u]['raw_mae_deg']:.1f} (no constant: {c[u]['n_rirs_without_constant']})" for u in UNITS))


# ------------------------------------------------------------------------------------------------------- tables and verdicts
def res(k, arm, step):
    p = E1 / (f"f{k}/step0" if arm == "locked" else f"f{k}/{arm}/evals/step{step}") / "results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


def unit_table(step):
    cv, rows = pd.read_csv(REPO / "reports/distill-cv/unit_table.csv").set_index("unit"), []
    for f in folds():
        k = f["fold"]; z = res(k, "locked", 0)
        for u in UNITS:
            c, t, l = cv.loc[f"f{k}-{u}"], z["teacher_twin"][u], z["heldout"][u]
            assert c.heldout == "+".join(f["heldout"])
            row = dict(unit=f"f{k}-{u}", fold=k, heldout=c.heldout, array=u, n_rirs=l["n_rirs"], n_positions=l["n_positions"], twin_r=t["within_mic_r"], twin_raw=t["raw_mae_deg"], twin_correct=t["unit_correct"],
                       locked_r=l["within_mic_r"], locked_raw=l["raw_mae_deg"], locked_correct=l["unit_correct"], const_raw=z["trainsrc_const"][u]["raw_mae_deg"], locked_synth=z["synth_1000"]["angle_mae_deg"])
            for a in ARMS:
                row.update({f"cv_{a}_r": c[f"{a}_r"], f"cv_{a}_raw": c[f"{a}_raw"], f"cv_{a}_correct": bool(c[f"{a}_correct"])})
                r = res(k, a, step)
                if r:
                    h = r["heldout"][u]
                    row.update({f"{a}_r": h["within_mic_r"], f"{a}_raw": h["raw_mae_deg"], f"{a}_raw_rir": h["raw_mae_deg_rir_median"], f"{a}_fold": h["fold_mae_deg"], f"{a}_dist": h["dist_mae_m"], f"{a}_edge": h["edge_fraction"],
                                f"{a}_order": h["pair_order_acc"], f"{a}_correct": h["unit_correct"], f"{a}_swap_raw": r["arrayswap"][u]["raw_mae_deg"], f"{a}_swap_r": r["arrayswap"][u]["within_mic_r"], f"{a}_memo_raw": r["train_memo"][u]["raw_mae_deg"],
                                f"{a}_synth": r["synth_1000"]["angle_mae_deg"], f"{a}_below_const": r["trainsrc_const"][u]["model_raw_on_these"] < r["trainsrc_const"][u]["raw_mae_deg"],
                                f"{a}_fidelity": bool(h["within_mic_r"] >= .8 * t["within_mic_r"] and h["raw_mae_deg"] <= t["raw_mae_deg"] + 10) if t["within_mic_r"] >= .5 else None})
            rows.append(row)
    return pd.DataFrame(rows)


def verdicts(t):
    V, need = {}, math.ceil(.75 * len(t))
    for a in ARMS:
        if f"{a}_r" not in t or t[f"{a}_r"].isna().any():
            continue
        nc, mr, bc = int(t[f"{a}_correct"].astype(bool).sum()), float(t[f"{a}_r"].mean()), int(t[f"{a}_below_const"].astype(bool).sum())
        fd = t[t.twin_r >= .5][f"{a}_fidelity"].astype(bool); gd = t.groupby("fold")[f"{a}_synth"].first(); lk = float(t.locked_synth.iloc[0])
        C = {"units correct >= 75 %": (nc >= need, f"{nc}/{len(t)}"), "mean within-mic r >= 0.5": (mr >= .5, f"{mr:+.3f}"), "raw below the training-source constant in >= 75 %": (bc >= need, f"{bc}/{len(t)}"),
             "fidelity in >= 75 % of counted units (>= 6)": (len(fd) >= 6 and fd.mean() >= .75, f"{int(fd.sum())}/{len(fd)}"),
             "synthetic guard <= locked + 2 deg (every fold)": (bool((gd <= lk + 2).all()), f"{gd.min():.2f}-{gd.max():.2f}, limit {lk + 2:.2f}")}
        met = sum(v[0] for v in C.values())
        d = t[f"{a}_r"] - t[f"cv_{a}_r"]; cvn = int(t[f"cv_{a}_correct"].sum()); cvm = float(t[f"cv_{a}_r"].mean())
        V[a] = {"framework": "WORKS" if met == 5 else "PARTIAL" if met else "DOES NOT WORK", "criteria": {k: {"met": bool(v[0]), "value": v[1]} for k, v in C.items()},
                "hypothesis": {"supported": bool(d.mean() >= .15 and nc >= cvn), "mean_r": mr, "cv_mean_r": cvm, "gain": float(d.mean()), "units_correct": nc, "cv_units_correct": cvn, "units_higher": int((d > 0).sum()), "units_lower": int((d < 0).sum())}}
    if len(V) == 2:
        d = t.D_r - t.L_r; hi, lo = int((d > 0).sum()), int((d < 0).sum())
        V["hypothesis"] = "SUPPORTED (" + ", ".join(a for a in ARMS if V[a]["hypothesis"]["supported"]) + ")" if any(V[a]["hypothesis"]["supported"] for a in ARMS) else "NOT SUPPORTED"
        V["D_vs_L"] = {"verdict": "D BETTER" if hi >= need and d.mean() >= .2 else "L BETTER" if lo >= need and -d.mean() >= .2 else "NEITHER BETTER", "units_D_higher": hi, "units_L_higher": lo, "mean_difference": float(d.mean())}
    return V


def md(t, cols):
    def c(v):
        return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else ("yes" if v else "no") if isinstance(v, bool) or type(v).__name__ == "bool_" else v if isinstance(v, str) else str(v)
    o = ["| " + " | ".join(n for n, _, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in t.to_dict("records"):
        o.append("| " + " | ".join(c(r.get(k)) if s is None or pd.isna(r.get(k, float("nan"))) else format(r[k], s) for _, k, s in cols) + " |")
    return "\n".join(o)


def tables():
    t, t0 = unit_table(STEPS), unit_table(EVERY)
    V = verdicts(t)
    (REP / "e1").mkdir(exist_ok=True); t.to_csv(REP / "e1/unit_table.csv", index=False, float_format="%.4f"); t0.to_csv(REP / "e1/unit_table_2500.csv", index=False, float_format="%.4f")
    (REP / "e1/verdicts.json").write_text(json.dumps(V, indent=1))
    n = {a: int(t[f"{a}_r"].notna().sum()) if f"{a}_r" in t else 0 for a in ARMS}
    main = [("unit", "unit", None), ("held out", "heldout", None), ("RIRs", "n_rirs", None), ("twin r", "twin_r", "+.2f"), ("twin raw", "twin_raw", ".1f"), ("zero-shot r", "locked_r", "+.2f"), ("zero-shot raw", "locked_raw", ".1f"), ("constant raw", "const_raw", ".1f")]
    for a in ARMS:
        main += [(f"{a} correct", f"{a}_correct", None), (f"{a} r", f"{a}_r", "+.2f"), (f"{a} r in CV", f"cv_{a}_r", "+.2f"), (f"{a} raw", f"{a}_raw", ".1f"), (f"{a} fidelity", f"{a}_fidelity", None)]
    ext = [("unit", "unit", None)] + [(f"{a} {n_}", f"{a}_{k}", s) for a in ARMS for n_, k, s in (("raw, RIR median", "raw_rir", ".1f"), ("folded", "fold", ".1f"), ("distance", "dist", ".2f"), ("edge", "edge", ".2f"), ("order", "order", ".2f"), ("swap raw", "swap_raw", ".1f"), ("memo raw", "memo_raw", ".1f"), ("guard", "synth", ".2f"))]
    o = ["# E1: interim unit table\n", f"Regenerated by `scripts/id_distill/e1.py tables` after every run. Units done at step 5 000: " + ", ".join(f"{a} {v}/12" for a, v in n.items()) + ".\n",
         "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, seed 42. Twin = locked model on the HT twins of the same RIRs (ceiling). Zero-shot = locked model on the measured RIRs. "
         "r = within-microphone r (per-RIR medians). raw = clip-level mean error (°). Fidelity – = not counted (twin r < 0.5).\n", "## Step 5 000 (judged)\n", md(t, main), "", "More metrics (memo: training pairs, 5 clips; guard: first 1 000 synthetic test clips; swap: array metadata exchanged):\n", md(t, ext), "",
         "## Step 2 500 (monitoring only)\n", md(t0, main), "", "## Verdict criteria" + ("" if len(V) == 4 else " (only for arms with all 12 units)") + "\n", "```json", json.dumps(V, indent=1), "```", ""]
    (REP / "e1_interim.md").write_text("\n".join(o))
    return t, V


# ------------------------------------------------------------------------------------------------------- queue
def report(k, arm):
    from eval_distill import git_push, status_line
    rd = E1 / f"f{k}/{arm}"
    for s in (EVERY, STEPS):
        r = evaluate(k, arm, rd / f"ckpt/step{s}.tar", rd / f"evals/step{s}")
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)  # two runs report in parallel; released when the process ends
    t, V = tables(); z = res(k, "locked", 0); h = r["heldout"]; cv = t[t.fold == k].set_index("array")
    status_line(f"E1 f{k} {arm} (held out {'+'.join(r['heldout_sources'])}) step {STEPS}: " + "; ".join(
        f"{u} {'correct' if h[u]['unit_correct'] else 'NOT correct'}, order {h[u]['pair_order_acc']:.2f}, r {h[u]['within_mic_r']:+.2f} (CV {cv[f'cv_{arm}_r'][u]:+.2f}, twin {cv.twin_r[u]:+.2f}), raw {h[u]['raw_mae_deg']:.1f} "
        f"(constant {cv.const_raw[u]:.1f}, twin {cv.twin_raw[u]:.1f})" for u in UNITS) + f"; memo raw {r['train_memo']['pooled']['raw_mae_deg']:.1f}; synthetic guard {r['synth_1000']['angle_mae_deg']:.2f} (locked {z['synth_1000']['angle_mae_deg']:.2f}).")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "e1_interim.md", REP / "e1"], f"id-distill E1: f{k} {arm} evaluated")
    print("evaluated and reported", flush=True)


def interrupted(rd):
    if rd.exists():
        o = rd.parent / "_interrupted"; o.mkdir(exist_ok=True); rd.rename(o / f"{rd.name}-{int(time.time())}")


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    gpus, info, mutex = os.environ.get("E1_GPUS", "0 1").split(), {f["fold"]: f for f in folds()}, threading.Lock()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    todo, tries = [(f["fold"], a) for f in folds() for a in ARMS], {}

    def train(k, arm, env, gpu):
        rd = E1 / f"f{k}/{arm}"
        interrupted(rd); rd.mkdir(parents=True)
        n = len(list((rd.parent / "_interrupted").glob(f"{arm}-*")))  # a rerun gets its own W&B id; the display name stays e1-f<k>-<arm>
        f = info[k]
        (rd / "fold_info.json").write_text(json.dumps({"id_distill": "E1", "fold": k, "heldout_sources": f["heldout"], "train_sources": f["train"], "filtered_train_pairs": f["kept_by_source_array"], "clamped_metadata": "height >= 2.5 m, RT60 >= 0.2 s",
                                                       "teacher_input": "HT twin", "judged_step": STEPS, "wandb_group": "id-distill", "attempt": n + 1}, indent=1))
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(rd), "--name", f"e1-f{k}-{arm}", "--id", f"e1-f{k}-{arm}" + (f"-r{n + 1}" if n else ""), "--group", "id-distill", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow",
                                 "--tags", "id-distill", "e1", f"fold-{k}", f"arm-{arm}", "--notes", f"E1 fold {k}, arm {arm}, attempt {n + 1}. Plan: reports/id-distill/EXPERIMENTS_ID_DISTILL.md"], cwd=REPO, env=env, stdout=open(rd / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        log(f"f{k} {arm}: training on GPU {gpu}")
        with open(rd / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", arm, "--pairs", str(E1 / f"f{k}/pairs_train.csv"), "--heldout", *f["heldout"], "--allow-s8", "--steps", str(STEPS), "--ckpt-every", str(EVERY), "--sigma", str(EXP / "sigma_HT.pt"),
                                "--extra-info", str(rd / "fold_info.json"), "--out", str(rd), "--device", "cuda:0"], cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (rd / "DONE").exists():
            return True
        sync.terminate(); log(f"f{k} {arm}: training stopped, exit {c}")
        with mutex:
            again = tries.get((k, arm), 0) == 0; tries[k, arm] = 1
            if again:
                todo.append((k, arm))
        status_line(f"E1 f{k} {arm}: training BLOCKED (exit {c}, see {rd}/train.log); " + ("rerun at the end." if again else "second failure, left."))
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"id-distill E1: f{k} {arm} blocked")
        return False

    def worker(gpu):
        env, ev = env_for(gpu), None
        while True:
            with mutex:
                if not todo:
                    break
                k, arm = todo.pop(0)
            rd = E1 / f"f{k}/{arm}"
            if not (rd / "DONE").exists() and not train(k, arm, env, gpu):
                continue
            if all(res(k, arm, s) for s in (EVERY, STEPS)):
                continue
            if ev:
                ev.wait()
            ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/id_distill'); import e1; e1.report({k}, {arm!r})"], cwd=REPO, env=env, stdout=open(rd / "eval.log", "a"), stderr=subprocess.STDOUT)
            log(f"f{k} {arm}: trained, evaluation started on GPU {gpu}")
        if ev:
            ev.wait()
        log(f"GPU {gpu}: no runs left")

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [(f["fold"], a) for f in folds() for a in ARMS if not res(f["fold"], a, STEPS)]
    log(f"chain done; runs without a final evaluation: {left}")


if __name__ == "__main__":
    {"refs": refs, "queue": queue, "tables": tables}[sys.argv[1]]()
