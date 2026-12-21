#!/usr/bin/env python3
"""ID-distill stage 9: L-full (EXPERIMENTS_ID_DISTILL.md, amendment F1): arm L with every parameter trainable
(train_distill.py --arm Lfull; BatchNorm statistics frozen through eval mode, as in L).

  check   trainable parameter counts of L and L-full (no forward pass)
  queue   18 runs (seed 2024 for all folds, then 2025, then 2026), one per GPU; runs in <EXP>/lfull/f<k>/s<seed>
  tables  reports/id-distill/lfull_interim.md, lfull/{unit_table_s<seed>.csv, claims.json}
  final   reports/id-distill/lfull.md (claims F-A to F-D at the top)

Evaluation as E1 (e1.evaluate), plus the held-out cleaning gap of stage 6 (dclean.gap) at step 5 000.

Claims (fixed before any result; seeds 2024-2026, step 5 000; L and D of the same seeds: E1 for 2024, stage 4b for 2025/2026):
  seed-mean r = mean of a unit's within-mic r over the three seeds; reversal = a (unit, seed) run with r <= -0.5 (36 runs per arm).
  F-A L-full better than L: seed-mean r higher in >= 9 of 12 units and mean difference >= +0.2; "L better" mirrored; else "neither better".
  F-B L-full against D: the same rule: "L-full better", "D better" or "neither better".
  F-C L-full reverses more than L: reversals(L-full) >= 14 and more than L in >= 2 of the 3 seeds; otherwise "not shown".
  F-D synthetic guard: every run's guard (first 1 000 synthetic test clips) <= the locked model's on the same subset + 2 deg; failing runs listed.
"Fair median" in the plan's pooled table is read as the training-source constant (median training label at the same microphone position).
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dclean  # noqa: E402
import e1  # noqa: E402
import e1_seeds  # noqa: E402
from e1 import E1, EVERY, EXP, PY, REP, REPO, STEPS, UNITS, evaluate, folds, md  # noqa: E402

sys.path.insert(0, str(REPO / "scripts/distill"))
LF = EXP / "lfull"
SEEDS, REV = (2024, 2025, 2026), -0.5


def rd(k, seed):
    return LF / f"f{k}/s{seed}"


def res(k, seed, step=STEPS):
    p = rd(k, seed) / f"evals/step{step}/results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


def gapf(k, seed):
    return LF / "gap" / f"clean_Lfull_f{k}_s{seed}.json"


def gap(k, seed):
    p = gapf(k, seed)
    return json.loads(p.read_text()) if p.exists() else None


def check():
    from common import LOCKED, build_model, load_state
    from train_distill import set_trainable
    o = {}
    for arm in ("L", "Lfull"):
        m = build_model(False); load_state(m, LOCKED)
        tr, fr = set_trainable(m, arm)
        o[arm] = {"trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad), "frozen_params": sum(p.numel() for p in m.parameters() if not p.requires_grad),
                  "trainable_tensors": len(tr), "frozen_tensors": len(fr), "frozen": fr}
    bn = [n for n, mm in m.named_modules() if isinstance(mm, __import__("torch").nn.modules.batchnorm._BatchNorm)]
    o["batchnorm_modules_in_eval_mode"] = bn
    o["newly_trainable"] = sorted(set(o["L"]["frozen"]) - set(o["Lfull"]["frozen"]))
    (LF / "check.json").write_text(json.dumps(o, indent=1))
    print({k: {q: v for q, v in o[k].items() if q != "frozen"} for k in ("L", "Lfull")}, len(o["newly_trainable"]), bn)
    return o


# ------------------------------------------------------------------------------------------------------- tables, claims
def table_lf(seed, step=STEPS):
    orig = e1.res
    e1.res = lambda k, arm, s: e1_seeds.E1_RES(k, "locked", 0) if arm == "locked" else (res(k, seed, s) if arm == "L" else None)
    try:
        t = e1.unit_table(step)
    finally:
        e1.res = orig
    return t.rename(columns={c: "F_" + c[2:] for c in t.columns if c.startswith("L_")}).drop(columns=[c for c in t.columns if c.startswith("D_")], errors="ignore")


def better(a, b, na, nb):
    d = a - b
    hi, lo = int((d > 0).sum()), int((d < 0).sum())
    v = f"{na} BETTER" if hi >= 9 and d.mean() >= .2 else f"{nb} BETTER" if lo >= 9 and -d.mean() >= .2 else "NEITHER BETTER"
    return {"verdict": v, f"units_{na}_higher": hi, f"units_{nb}_higher": lo, "mean_difference": float(d.mean())}


def claims(TB, TF):
    if not all("F_r" in TF[s] and TF[s].F_r.notna().all() for s in SEEDS):
        return {"complete": False}
    mF = sum(TF[s].F_r for s in SEEDS) / 3
    mL, mD = sum(TB[s].L_r for s in SEEDS) / 3, sum(TB[s].D_r for s in SEEDS) / 3
    rF, rL = {s: int((TF[s].F_r <= REV).sum()) for s in SEEDS}, {s: int((TB[s].L_r <= REV).sum()) for s in SEEDS}
    fc = sum(rF.values()) >= 14 and sum(rF[s] > rL[s] for s in SEEDS) >= 2
    lim = float(e1_seeds.E1_RES(1, "locked", 0)["synth_1000"]["angle_mae_deg"]) + 2
    g = {f"f{f['fold']}-s{s}": res(f["fold"], s)["synth_1000"]["angle_mae_deg"] for s in SEEDS for f in folds()}
    fail = {k: v for k, v in g.items() if v > lim}
    return {"complete": True, "F-A": better(mF, mL, "L-FULL", "L"), "F-B": better(mF, mD, "L-FULL", "D"),
            "F-C": {"verdict": "L-FULL REVERSES MORE" if fc else "NOT SHOWN", "reversals_Lfull": {str(s): rF[s] for s in SEEDS}, "reversals_L": {str(s): rL[s] for s in SEEDS},
                    "total_Lfull": sum(rF.values()), "total_L": sum(rL.values())},
            "F-D": {"verdict": "ALL RUNS WITHIN THE GUARD" if not fail else f"{len(fail)} RUN(S) ABOVE THE GUARD", "limit": lim, "min": min(g.values()), "max": max(g.values()), "failing": fail}}


def per_seed_rows(TB, TF):
    S = []
    for s in SEEDS:
        for who, col, get in (("L-full", "F", lambda k, s=s: res(k, s)), ("L", "L", lambda k, s=s: e1_seeds.res(k, "L", STEPS, s)), ("D", "D", lambda k, s=s: e1_seeds.res(k, "D", STEPS, s))):
            t = TF[s] if col == "F" else TB[s]
            if f"{col}_r" not in t or t[f"{col}_r"].isna().any():
                continue
            rs = [get(f["fold"]) for f in folds()]
            n = sum(r["heldout"]["pooled"]["n_clips"] for r in rs)
            p = {q: sum(r["heldout"]["pooled"][q] * r["heldout"]["pooled"]["n_clips"] for r in rs) / n for q in ("raw_mae_deg", "fold_mae_deg", "dist_mae_m", "edge_fraction")}
            gd = [r["synth_1000"]["angle_mae_deg"] for r in rs]
            S.append({"seed": s, "arm": who, "raw": p["raw_mae_deg"], "fold": p["fold_mae_deg"], "dist": p["dist_mae_m"], "edge": p["edge_fraction"], "r": float(t[f"{col}_r"].mean()),
                      "correct": int(t[f"{col}_correct"].astype(bool).sum()), "rev": int((t[f"{col}_r"] <= REV).sum()), "memo": float(np.mean([r["train_memo"]["pooled"]["raw_mae_deg"] for r in rs])),
                      "guard": f"{min(gd):.2f}-{max(gd):.2f}", "n_clips": n})
    return pd.DataFrame(S)


SC = [("seed", "seed", None), ("arm", "arm", None), ("raw (°)", "raw", ".1f"), ("folded (°)", "fold", ".1f"), ("distance (m)", "dist", ".2f"), ("edge", "edge", ".3f"), ("mean r", "r", "+.3f"),
      ("units correct (of 12)", "correct", None), ("reversals", "rev", None), ("memo raw (°)", "memo", ".1f"), ("guard (°)", "guard", None)]


def tables(final=False):
    TB = {s: e1_seeds.table(s) for s in SEEDS}
    TF = {s: table_lf(s) for s in SEEDS}
    TF0 = {s: table_lf(s, EVERY) for s in SEEDS}
    (REP / "lfull").mkdir(exist_ok=True)
    for s in SEEDS:
        TF[s].to_csv(REP / f"lfull/unit_table_s{s}.csv", index=False, float_format="%.4f")
    C = claims(TB, TF)
    (REP / "lfull/claims.json").write_text(json.dumps(C, indent=1))
    n = {s: int(TF[s].F_r.notna().sum()) if "F_r" in TF[s] else 0 for s in SEEDS}
    S = per_seed_rows(TB, TF)
    U = TB[2024][["unit", "heldout", "twin_r"]].copy()
    for s in SEEDS:
        U[f"F_r{s}"] = TF[s].F_r if "F_r" in TF[s] else float("nan")
        U[f"L_r{s}"], U[f"D_r{s}"] = TB[s].L_r, TB[s].D_r
    for c in "FLD":
        U[f"{c}_mean"] = U[[f"{c}_r{s}" for s in SEEDS]].mean(1, skipna=False)
    uc = [("unit", "unit", None), ("held out", "heldout", None), ("twin r", "twin_r", "+.2f")] + [(f"L-full r {s}", f"F_r{s}", "+.2f") for s in SEEDS] + [(f"L r {s}", f"L_r{s}", "+.2f") for s in SEEDS] + \
         [(f"D r {s}", f"D_r{s}", "+.2f") for s in SEEDS] + [("L-full seed-mean", "F_mean", "+.2f"), ("L seed-mean", "L_mean", "+.2f"), ("D seed-mean", "D_mean", "+.2f")]
    cols = [("unit", "unit", None), ("RIRs", "n_rirs", None)] + [(f"L-full {n_}", f"F_{k}", f) for n_, k, f in (("correct", "correct", None), ("r", "r", "+.2f"), ("raw", "raw", ".1f"), ("below constant", "below_const", None),
                                                                                                  ("swap raw", "swap_raw", ".1f"), ("memo raw", "memo_raw", ".1f"), ("guard", "synth", ".2f"))]
    Gr = pd.DataFrame([dict(fold=f["fold"], seed=s, **{q: g["pooled"][q] for q in ("trunk", "emb", "kl")}) for s in SEEDS for f in folds() for g in [gap(f["fold"], s)] if g])
    o = ["" if final else "# L-full (stage 9): interim\n",
         "Regenerated by `scripts/id_distill/lfull.py tables` after every run. L-full units done at step 5 000: " + ", ".join(f"s{s} {n[s]}/12" for s in SEEDS) + ".\n",
         "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, evaluation seed 42; judged step 5 000. L and D = the arms of the same seed (2024: E1; 2025, 2026: stage 4b). "
         "Raw etc. are clip-level means pooled over the six folds' held-out RIRs. r = within-microphone r. Guard = first 1 000 synthetic test clips (locked 19.26°).\n",
         "## Per seed\n", md(S, SC) if len(S) else "(none yet)", "", "## Per unit: within-mic r\n", md(U, uc), ""]
    for s in SEEDS:
        if "F_r" in TF[s] and TF[s].F_r.notna().any():
            o += [f"## L-full, seed {s}, step 5 000\n", md(TF[s], cols), "", "Step 2 500 (monitoring only): r " + " ".join(f"{x:+.2f}" for x in TF0[s].F_r) + "\n"]
    o += ["## Held-out cleaning gap of L-full (per fold; L-full has no teacher in training)\n", "The model on the measured clip against the locked model on the HT twin (held-out pairs with an HT pair file, 4 clips each, SNR 20 dB, seed 42).\n",
          md(Gr, [("fold", "fold", None), ("seed", "seed", None), ("L_trunk", "trunk", ".3f"), ("L_emb", "emb", ".3f"), ("L_KL", "kl", ".3f")]) if len(Gr) else "(none yet)", "",
          "## Claims\n", "```json", json.dumps(C, indent=1), "```", ""]
    body = "\n".join(o)
    (REP / "lfull_interim.md").write_text(body)
    return TB, TF, C, S, body


def final():
    TB, TF, C, S, body = tables(final=True)
    assert C["complete"], "not all 18 L-full runs are in"
    ck = json.loads((LF / "check.json").read_text())
    P = []
    z = lambda k, key: e1_seeds.E1_RES(k, "locked", 0)[key]["pooled"]  # noqa: E731

    def pool(rows):
        n = sum(x["n_clips"] for x in rows)
        return {q: sum(x[q] * x["n_clips"] for x in rows) / n for q in ("raw_mae_deg", "edge_fraction")}

    def gp(kind):
        g = [gap(f["fold"], s) for f in folds() for s in SEEDS] if kind == "Lfull" else [dclean.G(kind, f["fold"], s) for f in folds() for s in SEEDS] if kind == "D" else [dclean.G("locked", f["fold"]) for f in folds()]
        n = sum(x["pooled"]["n_clips"] for x in g)
        return {f"g_{q}": sum(x["pooled"][q] * x["pooled"]["n_clips"] for x in g) / n for q in ("trunk", "emb", "kl")}
    for nm, key, gk in (("locked model, zero-shot", "heldout", "locked"), ("locked model on the HT twins (ceiling)", "teacher_twin", None)):
        p = pool([z(f["fold"], key) for f in folds()])
        P.append(dict(what=nm, raw=p["raw_mae_deg"], edge=p["edge_fraction"], **(gp(gk) if gk else {})))
    c = [e1_seeds.E1_RES(f["fold"], "locked", 0)["trainsrc_const"]["pooled"] for f in folds()]
    P.append(dict(what="training-source constant (the 'fair median')", raw=sum(x["raw_mae_deg"] * x["n_rirs"] for x in c) / sum(x["n_rirs"] for x in c)))
    for who, gk in (("L-full", "Lfull"), ("L", None), ("D", "D")):
        s = S[S.arm == who]
        P.append(dict(what=f"{who}, seeds 2024-2026", raw=float((s.raw * s.n_clips).sum() / s.n_clips.sum()), edge=float((s.edge * s.n_clips).sum() / s.n_clips.sum()), r=float(s.r.mean()),
                      correct=f"{int(s.correct.sum())}/36", rev=f"{int(s.rev.sum())}/36", memo=float(s.memo.mean()), **(gp(gk) if gk else {})))
    P = pd.DataFrame(P)
    pc = [("", "what", None), ("raw (°)", "raw", ".1f"), ("edge", "edge", ".3f"), ("mean r", "r", "+.3f"), ("units correct", "correct", None), ("reversals", "rev", None), ("memo raw (°)", "memo", ".1f"),
          ("gap L_trunk", "g_trunk", ".3f"), ("gap L_emb", "g_emb", ".3f"), ("gap L_KL", "g_kl", ".3f")]
    a, b, cc, d = C["F-A"], C["F-B"], C["F-C"], C["F-D"]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    top = ["# L-full (stage 9): the whole model trained on the true labels\n",
           "Plan: `EXPERIMENTS_ID_DISTILL.md` stage 9 (amendment F1). Claims judged at step 5 000 on seeds 2024–2026 against L and D of the same seeds, with the rules coded in `scripts/id_distill/lfull.py` before any result.\n",
           f"Trainable parameters: L-full {ck['Lfull']['trainable_params']:,} (all {ck['Lfull']['trainable_tensors']} tensors; none frozen), L {ck['L']['trainable_params']:,} ({ck['L']['trainable_tensors']} tensors; {ck['L']['frozen_params']:,} frozen in "
           f"{ck['L']['frozen_tensors']} tensors: heads, head FiLM and all FiLM generators). BatchNorm statistics frozen in both (`{', '.join(ck['batchnorm_modules_in_eval_mode'])}` in eval mode).\n",
           "## Claims\n",
           f"- **F-A (L-full against L): {a['verdict']}.** L-full's seed-mean r higher in {a['units_L-FULL_higher']} of 12 units, L's in {a['units_L_higher']}; mean difference {a['mean_difference']:+.3f} (needed ≥ 9 units and ≥ +0.2).",
           f"- **F-B (L-full against D): {b['verdict']}.** L-full's seed-mean r higher in {b['units_L-FULL_higher']} of 12 units, D's in {b['units_D_higher']}; mean difference {b['mean_difference']:+.3f}.",
           f"- **F-C (L-full reverses more than L): {cc['verdict']}.** Reversals (r ≤ −0.5) of 36: L-full {cc['total_Lfull']} ({', '.join(f's{k} {v}' for k, v in cc['reversals_Lfull'].items())}), L {cc['total_L']} "
           f"({', '.join(f's{k} {v}' for k, v in cc['reversals_L'].items())}); needed ≥ 14 and more than L in ≥ 2 seeds.",
           f"- **F-D (synthetic guard): {d['verdict']}.** Guards {d['min']:.2f}–{d['max']:.2f}°, limit {d['limit']:.2f}° (locked + 2°)" + (f"; above: {d['failing']}" if d["failing"] else "") + ".", "",
           "## Pooled over the three seeds (descriptive)\n", "Clip-level means over all held-out RIRs of the six folds and three seeds; r over 36 unit-runs; memo = raw on the training pairs (5 clips), mean over runs; "
           "gap = held-out cleaning gap (model on the measured clip vs the locked model on the HT twin), clip-weighted. 'Fair median' read as the training-source constant.\n", md(P, pc), ""]
    tail = ["## Runs, commands, commit\n", "- W&B project `rec-rir-localization`, group `id-distill`: " + ", ".join(f"lfull-f{f['fold']}-s{s}" for s in SEEDS for f in folds()) + ".",
            "- Training: `train_distill.py --arm Lfull --pairs <EXP>/e1/f<k>/pairs_train.csv --heldout Sa Sb --allow-s8 --steps 5000 --ckpt-every 2500 --seed <seed>`; queue `scripts/id_distill/lfull.py queue`. "
            "Runs: `/storage/reie/experiments/id-distill/lfull/f<k>/s<seed>/`.", f"- Report generated at commit {commit} (`lfull.py final`).", ""]
    (REP / "lfull.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail))
    print("\n".join(top))


# ------------------------------------------------------------------------------------------------------- queue
def report(k, seed):
    from eval_distill import git_push, status_line
    d = rd(k, seed)
    for s in (EVERY, STEPS):
        r = evaluate(k, "Lfull", d / f"ckpt/step{s}.tar", d / f"evals/step{s}")
    if not gapf(k, seed).exists():
        (LF / "gap").mkdir(exist_ok=True)
        gapf(k, seed).write_text(json.dumps(dclean.gap(d / f"ckpt/step{STEPS}.tar", k) | {"ckpt": str(d / f"ckpt/step{STEPS}.tar")}, indent=1))
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    TB, *_ = tables()
    h, tb, g = r["heldout"], TB[seed].set_index("unit"), gap(k, seed)
    status_line(f"L-full f{k} seed {seed} (held out {'+'.join(r['heldout_sources'])}) step {STEPS}: " + "; ".join(
        f"{u} {'correct' if h[u]['unit_correct'] else 'NOT correct'}, r {h[u]['within_mic_r']:+.2f} (L {tb.loc[f'f{k}-{u}', 'L_r']:+.2f}, D {tb.loc[f'f{k}-{u}', 'D_r']:+.2f}), raw {h[u]['raw_mae_deg']:.1f}" for u in UNITS)
        + f"; held-out gap L_trunk/L_emb/L_KL {g['pooled']['trunk']:.3f}/{g['pooled']['emb']:.3f}/{g['pooled']['kl']:.3f}; memo raw {r['train_memo']['pooled']['raw_mae_deg']:.1f}; synthetic guard {r['synth_1000']['angle_mae_deg']:.2f}.")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "lfull_interim.md", REP / "lfull"], f"id-distill L-full: f{k} s{seed} evaluated")
    print("evaluated and reported", flush=True)


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    gpus, info, mutex = os.environ.get("E1_GPUS", "0 1").split(), {f["fold"]: f for f in folds()}, threading.Lock()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    todo, tries = [(f["fold"], s) for s in SEEDS for f in folds()], {}

    def train(k, seed, env, gpu):
        d = rd(k, seed)
        if d.exists():
            o = d.parent / "_interrupted"; o.mkdir(exist_ok=True); d.rename(o / f"{d.name}-{int(time.time())}")
        d.mkdir(parents=True)
        n = len(list((d.parent / "_interrupted").glob(f"{d.name}-*"))) if (d.parent / "_interrupted").exists() else 0
        f = info[k]
        (d / "fold_info.json").write_text(json.dumps({"id_distill": "L-full (stage 9)", "fold": k, "seed": seed, "heldout_sources": f["heldout"], "train_sources": f["train"], "filtered_train_pairs": f["kept_by_source_array"],
                                                      "clamped_metadata": "height >= 2.5 m, RT60 >= 0.2 s", "judged_step": STEPS, "wandb_group": "id-distill", "attempt": n + 1}, indent=1))
        name = f"lfull-f{k}-s{seed}"
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--id", name + (f"-r{n + 1}" if n else ""), "--group", "id-distill", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow",
                                 "--tags", "id-distill", "lfull", f"fold-{k}", f"seed-{seed}", "--notes", f"L-full fold {k}, seed {seed}. Plan: reports/id-distill/EXPERIMENTS_ID_DISTILL.md stage 9"],
                                cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        log(f"f{k} s{seed}: training on GPU {gpu}")
        with open(d / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", "Lfull", "--pairs", str(E1 / f"f{k}/pairs_train.csv"), "--heldout", *f["heldout"], "--allow-s8", "--steps", str(STEPS),
                                "--ckpt-every", str(EVERY), "--seed", str(seed), "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"], cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (d / "DONE").exists():
            return True
        sync.terminate(); log(f"f{k} s{seed}: training stopped, exit {c}")
        with mutex:
            again = tries.get((k, seed), 0) == 0; tries[k, seed] = 1
            if again:
                todo.append((k, seed))
        status_line(f"L-full f{k} s{seed}: training BLOCKED (exit {c}, see {d}/train.log); " + ("rerun at the end." if again else "second failure, left."))
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"id-distill L-full: f{k} s{seed} blocked")
        return False

    def worker(gpu):
        env, ev = env_for(gpu), None
        while True:
            with mutex:
                if not todo:
                    break
                k, seed = todo.pop(0)
            d = rd(k, seed)
            if not (d / "DONE").exists() and not train(k, seed, env, gpu):
                continue
            if all(res(k, seed, s) for s in (EVERY, STEPS)) and gap(k, seed):
                continue
            if ev:
                ev.wait()
            ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/id_distill'); import lfull; lfull.report({k}, {seed})"], cwd=REPO, env=env, stdout=open(d / "eval.log", "a"), stderr=subprocess.STDOUT)
            log(f"f{k} s{seed}: trained, evaluation started on GPU {gpu}")
        if ev:
            ev.wait()
        log(f"GPU {gpu}: no runs left")

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [(f["fold"], s) for s in SEEDS for f in folds() if not res(f["fold"], s)]
    log(f"chain done; runs without a final evaluation: {left}")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"check": check, "queue": queue, "tables": lambda: tables(), "final": final}[c]()
