#!/usr/bin/env python3
"""L-more (QUEUE 25c): E1 arm L with more microphone positions. Plan: EXPERIMENTS_POSITIONS.md, amendment 2026-12-25.

E1 arm L exactly (train_distill.py --arm L, 5 000 steps, effective batch 4, 50 % synthetic replay, same frozen parts, test sets and evaluation), but the real clip is drawn half from
G1 (the fold's E1 training pairs) and half from G2 (the A2-A5 pairs without the fold's held-out loudspeakers): --balance group, true-label losses on both. The pairs are K-more's
(k.pairs("more", fold)); arm L hears only the measured RIR, so the twins play no role. Runs <EXP>/lmore/f<k>-s<seed>, W&B lmore-f<k>-s<seed>, group positions.

  queue   12 runs (folds 1-6, seed 2024, then 2025), one training at a time; each evaluation overlaps the next training
  tables  reports/positions/Lmore_interim.md, Lmore/;  final  reports/positions/Lmore.md

Reading L-A (fixed in the plan, coded before any run): MORE POSITIONS HELP WITH LABELS if mean r (12 units) of L-more minus E1 L of the same seed, averaged over 2024 and 2025, >= +0.10 and
positive in both seeds; units correct (of 24) not lower than E1 L's; reversals (r <= -0.5) not higher. Otherwise NOT SHOWN. Guard as K: synthetic error <= 21.56 deg, first 1 000 standard clips.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k as K_  # noqa: E402
import e1_seeds  # noqa: E402
from e1 import E1, EVERY, EXP, PY, STEPS, UNITS, evaluate, md  # noqa: E402

LM, REP, REPO, GUARD, REV = EXP / "lmore", K_.REP, K_.REPO, K_.GUARD, K_.REV
SEEDS = (2024, 2025)
RUNS = [(k, s) for s in SEEDS for k in range(1, 7)]
NAMES = {"lmore": "L-more", "L": "E1 L", "D": "E1 D", "more": "K-more"}


def rd(k, s):
    return LM / f"f{k}-s{s}"


def res(k, s):
    p = rd(k, s) / f"evals/step{STEPS}/results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


def table():
    rows = []
    for arm in NAMES:
        for k, s in RUNS:
            r = res(k, s) if arm == "lmore" else K_.res("more", k, s) if arm == "more" else e1_seeds.res(k, arm, STEPS, s)
            if r is None:
                continue
            for u in UNITS:
                h = r["heldout"][u]
                rows.append(dict(arm=arm, fold=k, seed=s, unit=f"f{k}-{u}", r=h["within_mic_r"], correct=bool(h["unit_correct"]), raw=h["raw_mae_deg"], fold_err=h["fold_mae_deg"], dist=h["dist_mae_m"], edge=h["edge_fraction"],
                                 const=r["trainsrc_const"][u]["raw_mae_deg"], memo=r["train_memo"][u]["raw_mae_deg"], guard=r["synth_1000"]["angle_mae_deg"], n_clips=h["n_clips"]))
    return pd.DataFrame(rows)


def readings(t):
    R, g = {}, lambda a, s: t[(t.arm == a) & (t.seed == s)]
    if all(len(g(a, s)) == 12 for a in ("lmore", "L") for s in SEEDS):
        d = {s: float(g("lmore", s).r.mean() - g("L", s).r.mean()) for s in SEEDS}
        c = {a: sum(int(g(a, s).correct.sum()) for s in SEEDS) for a in ("lmore", "L")}
        v = {a: sum(int((g(a, s).r <= REV).sum()) for s in SEEDS) for a in ("lmore", "L")}
        ok = np.mean(list(d.values())) >= .10 and all(x > 0 for x in d.values()) and c["lmore"] >= c["L"] and v["lmore"] <= v["L"]
        R["L-A"] = {"verdict": "MORE POSITIONS HELP WITH LABELS" if ok else "NOT SHOWN", "mean_r_difference_per_seed": {str(s): x for s, x in d.items()}, "mean_difference": float(np.mean(list(d.values()))),
                    "units_correct": c, "reversals": v}
    x = t[t.arm == "lmore"].drop_duplicates(["fold", "seed"])
    if len(x):
        bad = x[x.guard > GUARD]
        R["guard"] = {"verdict": "ALL RUNS WITHIN THE GUARD" if bad.empty else f"{len(bad)} RUN(S) OUTSIDE THE GUARD (invalid)", "limit": GUARD, "range": [float(x.guard.min()), float(x.guard.max())],
                      "outside": [f"f{r.fold} s{r.seed}: {r.guard:.2f}" for r in bad.itertuples()]}
    return R


def tables(final=False):
    t = table(); R = readings(t)
    (REP / "Lmore").mkdir(parents=True, exist_ok=True)
    t.to_csv(REP / "Lmore/runs.csv", index=False, float_format="%.4f"); (REP / "Lmore/readings.json").write_text(json.dumps(R, indent=1))
    C = []
    for s in SEEDS:
        for a in NAMES:
            x = t[(t.arm == a) & (t.seed == s)]
            if len(x):
                C.append(dict(arm=NAMES[a], seed=s, units=len(x), r=x.r.mean(), correct=f"{int(x.correct.sum())}/{len(x)}", rev=int((x.r <= REV).sum()), raw=float((x.raw * x.n_clips).sum() / x.n_clips.sum()), memo=x.memo.mean(),
                              guard=f"{x.guard.min():.2f}-{x.guard.max():.2f}"))
    cc = [("arm", "arm", None), ("seed", "seed", None), ("units", "units", None), ("mean r", "r", "+.3f"), ("units correct", "correct", None), ("reversals", "rev", None), ("raw (°)", "raw", ".1f"), ("memo raw (°)", "memo", ".1f"), ("guard (°)", "guard", None)]
    uc = [("arm", "arm", None), ("seed", "seed", None), ("unit", "unit", None), ("correct", "correct", None), ("r", "r", "+.2f"), ("raw", "raw", ".1f"), ("folded", "fold_err", ".1f"), ("distance", "dist", ".2f"), ("edge", "edge", ".3f"),
          ("fair median raw", "const", ".1f"), ("memo raw", "memo", ".1f"), ("guard", "guard", ".2f")]
    body = "\n".join(["" if final else "# L-more (interim)\n", "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, evaluation seed 42; judged at step 5 000. Memorisation: the fold's E1 (G1) training pairs, 5 clips.\n",
                      "## Per arm and seed\n", md(pd.DataFrame(C), cc), "", "## Per unit\n", md(t.assign(arm=t.arm.map(NAMES)).sort_values(["seed", "arm", "fold", "unit"]), uc), "", "## Readings\n", "```json", json.dumps(R, indent=1), "```", ""])
    (REP / "Lmore_interim.md").write_text(body)
    return t, R, body


def final():
    t, R, body = tables(True)
    a, g = R["L-A"], R["guard"]
    top = ["# L-more: more positions with true labels\n", "Plan: `EXPERIMENTS_POSITIONS.md`, amendment 2026-12-25. Reading coded in `scripts/positions/lmore.py` before any run.\n", "## Readings\n",
           f"- **L-A (more positions help with labels): {a['verdict']}.** Mean r L-more − E1 L: " + ", ".join(f"s{s} {v:+.3f}" for s, v in a["mean_r_difference_per_seed"].items()) + f", mean {a['mean_difference']:+.3f} (needed ≥ +0.10, positive in both); "
           f"units correct {a['units_correct']['lmore']}/24 vs {a['units_correct']['L']}/24; reversals {a['reversals']['lmore']} vs {a['reversals']['L']}.",
           f"- **Guard: {g['verdict']}.** Range {g['range'][0]:.2f}–{g['range'][1]:.2f}°, limit {GUARD}°.", ""]
    tail = ["## Runs\n", "- W&B project `rec-rir-localization`, group `positions`, runs `lmore-f<k>-s<seed>`; folders `/storage/reie/experiments/id-distill/lmore/`.",
            "- `train_distill.py --arm L --pairs <run>/pairs_train.csv --balance group --heldout Sa Sb --allow-s8 --steps 5000 --ckpt-every 2500 --seed <seed>`; queue `scripts/positions/lmore.py queue`.", ""]
    (REP / "Lmore.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail)); print("\n".join(top))


def publish():
    """After the queue: Lmore.md, a STATUS summary, push. If runs are missing the reading is not made and STATUS says so."""
    from eval_distill import git_push, status_line
    left = [x for x in RUNS if not res(*x)]
    if left:
        tables(); status_line(f"QUEUE 25c L-more: queue ended but runs without a final evaluation: {left}. L-A is not read yet; L-full (25b) starts anyway.")
        git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "Lmore_interim.md", REP / "Lmore"], "L-more: queue ended, runs missing")
        return
    final(); t, R, _ = tables(True); a, g = R["L-A"], R["guard"]
    m = lambda n, s: t[(t.arm == n) & (t.seed == s)]  # noqa: E731
    status_line(f"QUEUE 25c SUMMARY, L-more (reports/positions/Lmore.md): L-A {a['verdict']}. Mean r L-more minus E1 L: " + ", ".join(f"s{s} {v:+.3f}" for s, v in a["mean_r_difference_per_seed"].items()) + f", mean {a['mean_difference']:+.3f} (needed >= +0.10, positive in both). "
                "Per seed (12 units, step 5000, held-out measured ID RIRs, SNR 20 dB): " + "; ".join(f"s{s} mean r L-more {m('lmore', s).r.mean():+.3f}, E1 L {m('L', s).r.mean():+.3f}, E1 D {m('D', s).r.mean():+.3f}" for s in SEEDS)
                + f". Units correct {a['units_correct']['lmore']}/24 vs E1 L {a['units_correct']['L']}/24; reversals {a['reversals']['lmore']} vs {a['reversals']['L']}. Guard: {g['verdict']}, {g['range'][0]:.2f}-{g['range'][1]:.2f} (limit {GUARD}). Continuing with 25b (L-full).")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "Lmore_interim.md", REP / "Lmore.md", REP / "Lmore"], f"L-more done: L-A {a['verdict']}")


def report(k, s):
    from eval_distill import git_push, status_line
    for st in (EVERY, STEPS):
        r = evaluate(k, "L-more", rd(k, s) / f"ckpt/step{st}.tar", rd(k, s) / f"evals/step{st}")
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    t, *_ = tables(); h = r["heldout"]
    b = t[(t.arm == "L") & (t.seed == s) & (t.fold == k)].set_index("unit")
    status_line(f"L-more f{k} seed {s} (held out {'+'.join(r['heldout_sources'])}) step {STEPS}: " + "; ".join(
        f"{u} {'correct' if h[u]['unit_correct'] else 'NOT correct'}, r {h[u]['within_mic_r']:+.2f} (E1 L {b.loc[f'f{k}-{u}', 'r']:+.2f}), raw {h[u]['raw_mae_deg']:.1f} (E1 L {b.loc[f'f{k}-{u}', 'raw']:.1f})" for u in UNITS)
        + f"; memo raw {r['train_memo']['pooled']['raw_mae_deg']:.1f}; guard {r['synth_1000']['angle_mae_deg']:.2f} (limit {GUARD}).")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "Lmore_interim.md", REP / "Lmore"], f"L-more: f{k} s{s} evaluated")
    print("evaluated and reported", flush=True)


def train(k, s, env, log):
    d, f = rd(k, s), K_.info()[k]
    if d.exists():
        o = LM / "_interrupted"; o.mkdir(exist_ok=True); d.rename(o / f"{d.name}-{int(time.time())}")
    d.mkdir(parents=True)
    P = K_.pairs("more", k); P.to_csv(d / "pairs_train.csv", index=False)
    assert set(P.group) == {"G1", "G2"} and P.angle_deg.notna().all() and P.radius_m.notna().all()
    (d / "fold_info.json").write_text(json.dumps({"positions": "L-more", "fold": k, "seed": s, "heldout_sources": f["heldout"], "train_sources": sorted(P.source.unique()), "n_pairs": len(P), "groups": P.group.value_counts().to_dict(),
                                                  "judged_step": STEPS, "wandb_group": "positions"}, indent=1))
    n = len(list((LM / "_interrupted").glob(f"{d.name}-*")))
    name = f"lmore-f{k}-s{s}"
    sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--id", name + (f"-r{n + 1}" if n else ""), "--group", "positions", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow", "--tags", "positions",
                             "lmore", f"fold-{k}", f"seed-{s}"], cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
    log(f"lmore f{k} s{s}: training ({len(P)} pairs)")
    with open(d / "train.log", "a") as lf:
        c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", "L", "--pairs", str(d / "pairs_train.csv"), "--balance", "group", "--heldout", *f["heldout"], "--allow-s8", "--steps", str(STEPS), "--ckpt-every", str(EVERY),
                            "--seed", str(s), "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"], cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if c == 0 and (d / "DONE").exists():
        return True
    sync.terminate(); log(f"lmore f{k} s{s}: training stopped, exit {c}")
    return False


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    env, ev, todo, failed = env_for(os.environ.get("E1_GPUS", "0").split()[0]), None, list(RUNS), set()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    while todo:
        k, s = todo.pop(0)
        if not (rd(k, s) / "DONE").exists() and not train(k, s, env, log):
            again = (k, s) not in failed; failed.add((k, s))
            if again:
                todo.append((k, s))
            status_line(f"L-more f{k} s{s}: training BLOCKED (see {rd(k, s)}/train.log); " + ("rerun at the end." if again else "second failure, left."))
            git_push([REPO / "reports/twin-adapt/STATUS.md"], f"L-more: f{k} s{s} blocked")
            continue
        if res(k, s):
            continue
        if ev:
            ev.wait()
        ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/positions'); import lmore; lmore.report({k}, {s})"], cwd=REPO, env=env, stdout=open(rd(k, s) / "eval.log", "a"), stderr=subprocess.STDOUT)
        log(f"lmore f{k} s{s}: evaluation started")
    if ev:
        ev.wait()
    log(f"chain done; runs without a final evaluation: {[x for x in RUNS if not res(*x)]}")


if __name__ == "__main__":
    {"queue": queue, "tables": lambda: tables(), "final": final, "publish": publish}[sys.argv[1]]()
