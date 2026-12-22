#!/usr/bin/env python3
"""K: the learning curve (reports/positions/EXPERIMENTS_POSITIONS.md, stage K). All runs = E1 arm D (train_distill.py --arm D, E1's fold pairs, sigma_HT,
5 000 steps, schedule, replay, frozen parts), differing only in the real training pairs.

  subsets  reports/positions/K_subsets.json (before any run): per fold, k = 4 drawn from the fold's training loudspeakers with
           numpy.random.default_rng(7000 + fold), then k = 3 from that k = 4 subset (nested); a subset that leaves an array with fewer than 2
           loudspeakers of >= 10 pairs is redrawn with the next rng draw
  g2       /storage/reie/data/positions-pairs/arrX-clamped/: the dechorate-arrX pairs (A2-A5) that pass the 2 ms rule, copied with the B1 clamps applied
           to the metadata only (room height >= 2.5 m, RT60 >= 0.2 s); the twin is the stored one; microphone-to-wall distance unchanged (outside the
           training range, kept); labels from the arrX tree (eval_but's loader)
  pairs    <EXP>/k/<run>/pairs_train.csv: K-fewer = the fold's E1 pairs of the subset's loudspeakers; K-more = group G1 (the fold's E1 pairs) + group G2
           (arrX-clamped without the fold's two held-out loudspeakers; S8 kept) -> --balance group --kl-groups G1
  queue    order: K-more seed 2024 (folds 1-6), K-fewer k = 3 and k = 4 (seed 2024), K-more seed 2025; one run per GPU
  tables   reports/positions/K_interim.md, K/{runs.csv, readings.json};  final -> reports/positions/K.md

Evaluation: e1.evaluate (held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, seed 42; array swap; memorisation on the E1 training
tree of the fold, i.e. G1 pairs, also for K-fewer, whose own training pairs are a subset of them; synthetic guard = first 1 000 standard clips) + the held-out
cleaning gap of D-clean (dclean.gap).
Readings (fixed in the plan, coded before any K run):
  K-A fewer positions hurt: mean r (12 units, seed 2024) ordered k3 < k4 < all and all - k3 >= +0.15, and units correct non-decreasing k3 <= k4 <= all;
      all - k3 < +0.05: "flat"; otherwise "unclear". "all" = E1 arm D, seed 2024.
  K-B more positions help: mean r of K-more minus E1 D, averaged over seeds 2024 and 2025, >= +0.10 and positive in both seeds; units correct (of 24) not lower
      than E1 D's; reversals (r <= -0.5) not higher than E1 D's. Otherwise "not shown".
  Guard: every run's synthetic error <= 21.56 deg (the plan's limit: 19.56 + 2 on the standard test); the guard here is the first 1 000 standard clips
      (locked 19.26 deg), so the plan's number is applied to it as written and locked + 2 on the same subset (21.26) is reported next to it.
"""
from __future__ import annotations

import fcntl
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/id_distill"), str(REPO / "scripts/distill"), str(REPO)]
import dclean  # noqa: E402
import e1  # noqa: E402
import e1_seeds  # noqa: E402
from e1 import E1, EVERY, EXP, PY, STEPS, UNITS, evaluate, folds, md  # noqa: E402

K = EXP / "k"
REP = REPO / "reports/positions"
G2 = Path("/storage/reie/data/positions-pairs/arrX-clamped")
ARRX = Path("/storage/reie/data/twin-adapt-pairs/dechorate-arrX")
GUARD, REV = 21.56, -0.5


def info():
    return {f["fold"]: f for f in folds()}


# ------------------------------------------------------------------------------------------------------- subsets, pairs
def subsets():
    p = REP / "K_subsets.json"
    if p.exists():
        return json.loads(p.read_text())
    out = {"rule": "rng = numpy.random.default_rng(7000 + fold); k4 = sorted(rng.choice(train, 4, replace=False)) until valid; then k3 = sorted(rng.choice(k4, 3, replace=False)) "
                   "until valid; valid = every array keeps >= 2 loudspeakers with >= 10 training pairs", "folds": {}}
    for k, f in info().items():
        tr = pd.read_csv(E1 / f"f{k}/pairs_train.csv"); tr["array"] = tr.mic.str[:2]
        n = tr.groupby(["array", "source"]).size()
        ok = lambda S: all(sum(n.get((a, s), 0) >= 10 for s in S) >= 2 for a in UNITS)  # noqa: E731
        rng = np.random.default_rng(7000 + k)
        draws = []
        while True:
            k4 = sorted(rng.choice(f["train"], 4, replace=False).tolist()); draws.append(("k4", k4, ok(k4)))
            if not ok(k4):
                continue
            if not any(ok(c) for c in itertools.combinations(k4, 3)):
                continue
            while True:
                k3 = sorted(rng.choice(k4, 3, replace=False).tolist()); draws.append(("k3", k3, ok(k3)))
                if ok(k3):
                    break
            break
        out["folds"][str(k)] = {"heldout": f["heldout"], "train": f["train"], "k4": k4, "k3": k3, "draws": draws,
                                "pairs": {"k4": int(tr.source.isin(k4).sum()), "k3": int(tr.source.isin(k3).sum()), "all": len(tr)},
                                "per_array_source_pairs": {f"{a}_{s}": int(v) for (a, s), v in n.items()}}
    p.write_text(json.dumps(out, indent=1))
    return out


def g2():
    from scripts.eval_but import load_rotated_but_entries
    if (G2 / "index.csv").exists():
        return pd.read_csv(G2 / "index.csv")
    (G2 / "twin").mkdir(parents=True, exist_ok=True)
    x = pd.read_csv(ARRX / "index.csv")
    x = x[~x.excluded].copy()
    root = Path("/storage/reie/data/dechorate-arrX")
    lab = {str(Path(e["rir_path"]).parent.parent.relative_to(root.resolve())): (float(e["angle_deg"]), float(e["radius_m"])) for e in load_rotated_but_entries(root)}
    rows = []
    for r in x.itertuples():
        d = dict(np.load(r.twin_path))
        h0, t0 = float(d["room_sz"][2]), float(np.ravel(d["RT60"])[0])
        d["room_sz"] = np.array([d["room_sz"][0], d["room_sz"][1], max(h0, 2.5)], dtype=np.float64)
        d["RT60"] = np.float64(max(t0, 0.2))
        f = G2 / "twin" / r.name
        np.savez(f, **d)
        a, rad = lab[r.rel]
        rows.append(dict(rel=r.rel, name=r.name, room=r.room, mic=r.mic, source=r.source, twin_path=str(f), angle_deg=a, radius_m=rad, height_orig=h0, rt60_orig=t0, group="G2"))
    d = pd.DataFrame(rows); d.to_csv(G2 / "index.csv", index=False)
    print("G2:", len(d), "pairs;", d.groupby(d.mic.str[:2]).size().to_dict(), "| heights", sorted(d.height_orig.unique()), "| RT60 < 0.2:", int((d.rt60_orig < .2).sum()))
    return d


RUNS = [("more", k, 2024) for k in range(1, 7)] + [(f"k{n}", k, 2024) for n in (3, 4) for k in range(1, 7)] + [("more", k, 2025) for k in range(1, 7)]


def rd(kind, k, s):
    return K / f"{kind}-f{k}-s{s}"


def pairs(kind, k):
    S = subsets()["folds"][str(k)]
    tr = pd.read_csv(E1 / f"f{k}/pairs_train.csv")
    if kind in ("k3", "k4"):
        return tr[tr.source.isin(S[kind])].reset_index(drop=True)
    g = g2()
    g = g[~g.source.isin(S["heldout"])]
    return pd.concat([tr.assign(group="G1"), g], ignore_index=True)


# ------------------------------------------------------------------------------------------------------- results, tables
def res(kind, k, s, step=STEPS):
    p = rd(kind, k, s) / f"evals/step{step}/results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


def table():
    rows = []
    for kind, k, s in RUNS + [("all", k, 2024) for k in range(1, 7)] + [("all", k, 2025) for k in range(1, 7)]:
        r = e1_seeds.res(k, "D", STEPS, s) if kind == "all" else res(kind, k, s)
        if r is None:
            continue
        for u in UNITS:
            h = r["heldout"][u]
            rows.append(dict(kind=kind, fold=k, seed=s, unit=f"f{k}-{u}", r=h["within_mic_r"], correct=bool(h["unit_correct"]), raw=h["raw_mae_deg"], fold_err=h["fold_mae_deg"], dist=h["dist_mae_m"],
                             edge=h["edge_fraction"], memo=r["train_memo"][u]["raw_mae_deg"], const=r["trainsrc_const"][u]["raw_mae_deg"], guard=r["synth_1000"]["angle_mae_deg"], n_clips=h["n_clips"],
                             **({f"gap_{q}": r["gap"]["pooled"][q] for q in ("trunk", "emb", "kl")} if "gap" in r else {})))
    return pd.DataFrame(rows)


def readings(t):
    def grp(kind, s):
        x = t[(t.kind == kind) & (t.seed == s)]
        return x if len(x) == 12 else None
    R = {}
    k3, k4, al = grp("k3", 2024), grp("k4", 2024), grp("all", 2024)
    if k3 is not None and k4 is not None and al is not None:
        m = {n: float(x.r.mean()) for n, x in (("k3", k3), ("k4", k4), ("all", al))}
        c = {n: int(x.correct.sum()) for n, x in (("k3", k3), ("k4", k4), ("all", al))}
        d = m["all"] - m["k3"]
        hurt = m["k3"] < m["k4"] < m["all"] and d >= .15 and c["k3"] <= c["k4"] <= c["all"]
        R["K-A"] = {"verdict": "FEWER POSITIONS HURT" if hurt else "FLAT" if d < .05 else "UNCLEAR", "mean_r": m, "units_correct": c, "all_minus_k3": d}
    mo = {s: grp("more", s) for s in (2024, 2025)}
    al = {s: grp("all", s) for s in (2024, 2025)}
    if all(v is not None for v in (*mo.values(), *al.values())):
        dif = {s: float(mo[s].r.mean() - al[s].r.mean()) for s in mo}
        cm, ca = sum(int(mo[s].correct.sum()) for s in mo), sum(int(al[s].correct.sum()) for s in al)
        rm, ra = sum(int((mo[s].r <= REV).sum()) for s in mo), sum(int((al[s].r <= REV).sum()) for s in al)
        help_ = np.mean(list(dif.values())) >= .10 and all(v > 0 for v in dif.values()) and cm >= ca and rm <= ra
        R["K-B"] = {"verdict": "MORE POSITIONS HELP" if help_ else "NOT SHOWN", "mean_r_difference_per_seed": {str(k): v for k, v in dif.items()}, "mean_difference": float(np.mean(list(dif.values()))),
                    "units_correct_more": cm, "units_correct_D": ca, "reversals_more": rm, "reversals_D": ra}
    g = t[t.kind != "all"].drop_duplicates(["kind", "fold", "seed"])
    if len(g):
        bad = g[g.guard > GUARD]
        R["guard"] = {"verdict": "ALL RUNS WITHIN THE GUARD" if bad.empty else f"{len(bad)} RUN(S) OUTSIDE THE GUARD (invalid)", "limit": GUARD, "locked_plus_2_same_subset": 21.26,
                      "range": [float(g.guard.min()), float(g.guard.max())], "outside": [f"{r.kind} f{r.fold} s{r.seed}: {r.guard:.2f}" for r in bad.itertuples()],
                      "above_21.26": [f"{r.kind} f{r.fold} s{r.seed}: {r.guard:.2f}" for r in g[g.guard > 21.26].itertuples()]}
    if "K-A" in R and "K-B" in R:
        a, b = R["K-A"]["verdict"], R["K-B"]["verdict"]
        R["next"] = ("D-big with the P0 data (the planner writes it)" if a == "FEWER POSITIONS HURT" or b == "MORE POSITIONS HELP" else
                     "close the experiments and write the real-data section with current results" if a == "FLAT" and b == "NOT SHOWN" else "the planner and the author decide")
    return R


def tables(final=False):
    t = table()
    R = readings(t)
    (REP / "K").mkdir(parents=True, exist_ok=True)
    t.to_csv(REP / "K/runs.csv", index=False, float_format="%.4f"); (REP / "K/readings.json").write_text(json.dumps(R, indent=1))
    C = []
    for kind, s in (("k3", 2024), ("k4", 2024), ("all", 2024), ("more", 2024), ("all", 2025), ("more", 2025)):
        x = t[(t.kind == kind) & (t.seed == s)]
        if len(x):
            C.append(dict(kind={"all": "E1 D (all)", "more": "K-more", "k3": "k = 3", "k4": "k = 4"}[kind], seed=s, units=len(x), r=x.r.mean(), correct=f"{int(x.correct.sum())}/{len(x)}", rev=int((x.r <= REV).sum()),
                          raw=float((x.raw * x.n_clips).sum() / x.n_clips.sum()), memo=x.memo.mean(), guard=f"{x.guard.min():.2f}-{x.guard.max():.2f}",
                          gap_emb=x.gap_emb.mean() if "gap_emb" in x and x.gap_emb.notna().any() else float("nan")))
    C = pd.DataFrame(C)
    cc = [("arm", "kind", None), ("seed", "seed", None), ("units", "units", None), ("mean r", "r", "+.3f"), ("units correct", "correct", None), ("reversals", "rev", None), ("raw (°)", "raw", ".1f"),
          ("memo raw (°)", "memo", ".1f"), ("guard (°)", "guard", None), ("gap L_emb", "gap_emb", ".3f")]
    uc = [("arm", "kind", None), ("seed", "seed", None), ("unit", "unit", None), ("correct", "correct", None), ("r", "r", "+.2f"), ("raw", "raw", ".1f"), ("folded", "fold_err", ".1f"), ("distance", "dist", ".2f"),
          ("edge", "edge", ".3f"), ("fair median raw", "const", ".1f"), ("memo raw", "memo", ".1f"), ("guard", "guard", ".2f")]
    o = ["" if final else "# K: the learning curve (interim)\n", "Regenerated by `scripts/positions/k.py tables` after every pair. Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, evaluation seed 42; judged step 5 000. "
         "E1 D (all) = arm D of E1 / stage 4b of the same seed. Subsets: `K_subsets.json`.\n", "## The curve\n", md(C, cc) if len(C) else "(none yet)", "", "## Per unit\n",
         md(t.sort_values(["seed", "kind", "fold", "unit"]), uc) if len(t) else "(none yet)", "", "## Readings\n", "```json", json.dumps(R, indent=1), "```", ""]
    body = "\n".join(o)
    (REP / "K_interim.md").write_text(body)
    return t, R, C, body


def final():
    t, R, C, body = tables(final=True)
    a, b, g = R["K-A"], R["K-B"], R["guard"]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    top = ["# K: the learning curve (fewer and more measured positions)\n", "Plan: `reports/positions/EXPERIMENTS_POSITIONS.md`, stage K. Readings coded in `scripts/positions/k.py` before any K run.\n", "## Readings\n",
           f"- **K-A (fewer positions hurt): {a['verdict']}.** Mean r (12 units, seed 2024): k = 3 {a['mean_r']['k3']:+.3f}, k = 4 {a['mean_r']['k4']:+.3f}, all {a['mean_r']['all']:+.3f} (all − k3 {a['all_minus_k3']:+.3f}; "
           f"needed ordered and ≥ +0.15); units correct {a['units_correct']['k3']}, {a['units_correct']['k4']}, {a['units_correct']['all']} (needed non-decreasing).",
           f"- **K-B (more positions help): {b['verdict']}.** Mean r K-more − E1 D: " + ", ".join(f"s{k} {v:+.3f}" for k, v in b["mean_r_difference_per_seed"].items()) + f", mean {b['mean_difference']:+.3f} (needed ≥ +0.10, positive in both); "
           f"units correct {b['units_correct_more']}/24 vs {b['units_correct_D']}/24; reversals {b['reversals_more']} vs {b['reversals_D']}.",
           f"- **Guard: {g['verdict']}.** Range {g['range'][0]:.2f}–{g['range'][1]:.2f}°, limit {GUARD}° (as written; locked + 2 on the same 1 000-clip subset = 21.26°" + (f"; above 21.26: {', '.join(g['above_21.26'])}" if g["above_21.26"] else "") + ").",
           f"- **Next step (the plan's table): {R['next']}.**", ""]
    tail = ["## Runs, commands, commit\n", "- W&B project `rec-rir-localization`, group `positions`: " + ", ".join(f"k-{kind}-f{k}-s{s}" for kind, k, s in RUNS) + ".",
            "- Training: `train_distill.py --arm D --pairs <EXP>/k/<run>/pairs_train.csv --heldout Sa Sb --allow-s8 --steps 5000 --ckpt-every 2500 --sigma <EXP>/sigma_HT.pt --seed <seed>` "
            "(K-more also `--balance group --kl-groups G1`); queue `scripts/positions/k.py queue`. Runs: `/storage/reie/experiments/id-distill/k/`.", f"- Report generated at commit {commit}.", ""]
    (REP / "K.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail))
    print("\n".join(top))
    return R


# ------------------------------------------------------------------------------------------------------- queue
def report(kind, k, s):
    from eval_distill import git_push, status_line
    d = rd(kind, k, s)
    for st in (EVERY, STEPS):
        r = evaluate(k, f"D-{kind}", d / f"ckpt/step{st}.tar", d / f"evals/step{st}")
    p = d / f"evals/step{STEPS}/results.json"
    r = json.loads(p.read_text())
    if "gap" not in r:
        r["gap"] = dclean.gap(d / f"ckpt/step{STEPS}.tar", k); p.write_text(json.dumps(r, indent=1, default=float))
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    t, R, *_ = tables()
    dD = t[(t.kind == "all") & (t.seed == s) & (t.fold == k)].set_index("unit")
    h = r["heldout"]
    status_line(f"K {kind} f{k} seed {s} (held out {'+'.join(r['heldout_sources'])}) step {STEPS}: " + "; ".join(
        f"{u} {'correct' if h[u]['unit_correct'] else 'NOT correct'}, r {h[u]['within_mic_r']:+.2f} (E1 D {dD.loc[f'f{k}-{u}', 'r']:+.2f}), raw {h[u]['raw_mae_deg']:.1f} (E1 D {dD.loc[f'f{k}-{u}', 'raw']:.1f})" for u in UNITS)
        + f"; memo raw {r['train_memo']['pooled']['raw_mae_deg']:.1f}; guard {r['synth_1000']['angle_mae_deg']:.2f} (limit {GUARD}).")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "K_interim.md", REP / "K"], f"K: {kind} f{k} s{s} evaluated")
    print("evaluated and reported", flush=True)


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    subsets(); g2()
    gpus, inf, mutex = os.environ.get("E1_GPUS", "0 1").split(), info(), threading.Lock()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    todo, tries = list(RUNS), {}

    def train(kind, k, s, env, gpu):
        d = rd(kind, k, s)
        if d.exists():
            o = K / "_interrupted"; o.mkdir(parents=True, exist_ok=True); d.rename(o / f"{d.name}-{int(time.time())}")
        d.mkdir(parents=True)
        P = pairs(kind, k); P.to_csv(d / "pairs_train.csv", index=False)
        f = inf[k]
        (d / "fold_info.json").write_text(json.dumps({"positions": "K", "kind": kind, "fold": k, "seed": s, "heldout_sources": f["heldout"], "train_sources": sorted(P.source.unique()),
                                                      "n_pairs": len(P), "groups": P.group.value_counts().to_dict() if "group" in P else None, "judged_step": STEPS, "wandb_group": "positions"}, indent=1))
        name = f"k-{kind}-f{k}-s{s}"
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--group", "positions", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow",
                                 "--tags", "positions", "k", kind, f"fold-{k}", f"seed-{s}"], cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        extra = ["--balance", "group", "--kl-groups", "G1"] if kind == "more" else []
        log(f"{kind} f{k} s{s}: training on GPU {gpu} ({len(P)} pairs)")
        with open(d / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", "D", "--pairs", str(d / "pairs_train.csv"), "--heldout", *f["heldout"], "--allow-s8", "--steps", str(STEPS), "--ckpt-every", str(EVERY),
                                "--sigma", str(EXP / "sigma_HT.pt"), "--seed", str(s), *extra, "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"],
                               cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (d / "DONE").exists():
            return True
        sync.terminate(); log(f"{kind} f{k} s{s}: training stopped, exit {c}")
        with mutex:
            again = tries.get((kind, k, s), 0) == 0; tries[kind, k, s] = 1
            if again:
                todo.append((kind, k, s))
        status_line(f"K {kind} f{k} s{s}: training BLOCKED (exit {c}, see {d}/train.log); " + ("rerun at the end." if again else "second failure, left."))
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"K: {kind} f{k} s{s} blocked")
        return False

    def worker(gpu):
        env, ev = env_for(gpu), None
        while True:
            with mutex:
                if not todo:
                    break
                kind, k, s = todo.pop(0)
            d = rd(kind, k, s)
            if not (d / "DONE").exists() and not train(kind, k, s, env, gpu):
                continue
            r = res(kind, k, s)
            if r and "gap" in r:
                continue
            if ev:
                ev.wait()
            ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/positions'); import k; k.report({kind!r}, {k}, {s})"], cwd=REPO, env=env, stdout=open(d / "eval.log", "a"), stderr=subprocess.STDOUT)
            log(f"{kind} f{k} s{s}: evaluation started on GPU {gpu}")
        if ev:
            ev.wait()
        log(f"GPU {gpu}: no runs left")

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [(kind, k, s) for kind, k, s in RUNS if not res(kind, k, s)]
    log(f"chain done; runs without a final evaluation: {left}")


if __name__ == "__main__":
    {"subsets": lambda: print(json.dumps({k: {q: v[q] for q in ("heldout", "k4", "k3", "pairs")} for k, v in subsets()["folds"].items()}, indent=1)),
     "g2": g2, "queue": queue, "tables": lambda: tables(), "final": final}[sys.argv[1]]()
