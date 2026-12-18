#!/usr/bin/env python3
"""ID-distill stage 4b (EXPERIMENTS_ID_DISTILL.md, amendments C1, C2): E1 with training seeds 2025 and 2026.

  queue   24 single-GPU runs (seed 2025 for all folds, D and L of fold 1, then fold 2, ...; then seed 2026), one at a time per GPU
          (E1_GPUS, default "0 1"); runs in <EXP>/e1-seeds/f<k>/<arm>-s<seed>; everything else exactly as E1 (e1.py: same pairs, sigma,
          steps, evaluation, references in <EXP>/e1/f<k>/step0); an interrupted run folder goes to f<k>/_interrupted/ and reruns from the start
  tables  reports/id-distill/e1_seeds_interim.md, e1_seeds/{unit_table_s<seed>.csv, claims.json}
  final   reports/id-distill/e1_seeds.md (claims at the top)

Claims (fixed before any result; judged on seeds 2025 and 2026 only, step 5 000):
  seed-mean r of a unit = mean of its within-mic r over the two new seeds; reversal = a (unit, seed) run with within-mic r <= -0.5.
  Claim 1 "D better": D's seed-mean r > L's in >= 9 of 12 units and mean over units of (D - L) seed-mean r >= 0.2; "L better" mirrored;
          otherwise "neither better".
  Claim 2 "D reverses less": reversals(D) <= reversals(L) / 2 (of 24 runs each), reversals(L) >= 4, and D has fewer reversals than L in
          each new seed separately; mirrored for "L reverses less"; otherwise "not shown".
Seed 2024 = the E1 runs (e1.py), reported next to the new seeds but not used by any claim.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1  # noqa: E402
from e1 import ARMS, E1, EVERY, EXP, PY, REP, REPO, STEPS, UNITS, evaluate, folds, md  # noqa: E402

ES = EXP / "e1-seeds"
NEW, ALL = (2025, 2026), (2024, 2025, 2026)
REV = -0.5
E1_RES = e1.res  # the E1 (seed 2024) results; e1.res is redirected per seed inside table()


def rd(k, arm, seed):
    return E1 / f"f{k}/{arm}" if seed == 2024 else ES / f"f{k}/{arm}-s{seed}"


def res(k, arm, step, seed):
    if arm == "locked" or seed == 2024:
        return E1_RES(k, arm, step)
    p = rd(k, arm, seed) / f"evals/step{step}/results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


def table(seed, step=STEPS):
    """e1.unit_table for one seed (e1.res redirected to that seed's runs)."""
    orig = e1.res
    e1.res = lambda k, arm, s: res(k, arm, s, seed)
    try:
        return e1.unit_table(step)
    finally:
        e1.res = orig


# ------------------------------------------------------------------------------------------------------- claims
def claims(T):
    """T: {seed: unit table at step 5 000}. Only complete arms of the new seeds are judged."""
    done = all(f"{a}_r" in T[s] and T[s][f"{a}_r"].notna().all() for s in NEW for a in ARMS)
    if not done:
        return {"complete": False}
    need = math.ceil(.75 * 12)
    m = {a: sum(T[s][f"{a}_r"] for s in NEW) / len(NEW) for a in ARMS}
    d = m["D"] - m["L"]
    hi, lo = int((d > 0).sum()), int((d < 0).sum())
    c1 = "D BETTER" if hi >= need and d.mean() >= .2 else "L BETTER" if lo >= need and -d.mean() >= .2 else "NEITHER BETTER"
    rev = {a: {s: int((T[s][f"{a}_r"] <= REV).sum()) for s in NEW} for a in ARMS}
    tot = {a: sum(rev[a].values()) for a in ARMS}

    def less(x, y):
        return tot[x] <= tot[y] / 2 and tot[y] >= 4 and all(rev[x][s] < rev[y][s] for s in NEW)
    c2 = "D REVERSES LESS" if less("D", "L") else "L REVERSES LESS" if less("L", "D") else "NOT SHOWN"
    return {"complete": True, "claim1": {"verdict": c1, "units_D_higher": hi, "units_L_higher": lo, "mean_difference": float(d.mean()),
                                         "seed_mean_r": {a: [round(float(x), 4) for x in m[a]] for a in ARMS}},
            "claim2": {"verdict": c2, "reversals": {a: {str(s): rev[a][s] for s in NEW} for a in ARMS}, "total": tot}}


def tables(final=False):
    T = {s: table(s) for s in ALL}
    T0 = {s: table(s, EVERY) for s in NEW}
    (REP / "e1_seeds").mkdir(exist_ok=True)
    for s in NEW:
        T[s].to_csv(REP / f"e1_seeds/unit_table_s{s}.csv", index=False, float_format="%.4f")
        T0[s].to_csv(REP / f"e1_seeds/unit_table_s{s}_2500.csv", index=False, float_format="%.4f")
    C = claims(T)
    (REP / "e1_seeds/claims.json").write_text(json.dumps(C, indent=1))
    n = {(a, s): int(T[s][f"{a}_r"].notna().sum()) if f"{a}_r" in T[s] else 0 for a in ARMS for s in NEW}

    # per unit and arm: r per seed, mean, range
    U = T[2024][["unit", "heldout", "twin_r"]].copy()
    for a in ARMS:
        for s in ALL:
            U[f"{a}_r{s}"] = T[s][f"{a}_r"] if f"{a}_r" in T[s] else float("nan")
        rs = U[[f"{a}_r{s}" for s in ALL]]
        U[f"{a}_mean"], U[f"{a}_range"] = rs.mean(1, skipna=False), rs.max(1, skipna=False) - rs.min(1, skipna=False)
        U[f"{a}_newmean"] = U[[f"{a}_r{s}" for s in NEW]].mean(1, skipna=False)
    uc = [("unit", "unit", None), ("held out", "heldout", None), ("twin r", "twin_r", "+.2f")] + [x for a in ARMS for x in
          [(f"{a} r {s}", f"{a}_r{s}", "+.2f") for s in ALL] + [(f"{a} mean (3 seeds)", f"{a}_mean", "+.2f"), (f"{a} range", f"{a}_range", ".2f"), (f"{a} mean 2025/26", f"{a}_newmean", "+.2f")]]

    # per seed: E1 framework criteria (descriptive) and reversals
    S = []
    for s in ALL:
        V = e1.verdicts(T[s])
        for a in ARMS:
            if a not in V:
                continue
            row = {"seed": s, "arm": a, "framework": V[a]["framework"], "reversals": int((T[s][f"{a}_r"] <= REV).sum())}
            row.update({k: c["value"] + (" ✓" if c["met"] else " ✗") for k, c in V[a]["criteria"].items()})
            S.append(row)
    S = pd.DataFrame(S)
    crit = ["units correct >= 75 %", "mean within-mic r >= 0.5", "raw below the training-source constant in >= 75 %", "fidelity in >= 75 % of counted units (>= 6)", "synthetic guard <= locked + 2 deg (every fold)"]
    sc = [("seed", "seed", None), ("arm", "arm", None), ("framework", "framework", None), ("units correct", crit[0], None), ("mean r", crit[1], None), ("below constant", crit[2], None),
          ("fidelity", crit[3], None), ("guard", crit[4], None), ("reversals (r ≤ −0.5)", "reversals", None)]

    o = ["# E1 seed replicates (stage 4b): interim\n" if not final else "",
         "Regenerated by `scripts/id_distill/e1_seeds.py tables` after every run. Runs done at step 5 000: " + ", ".join(f"{a} s{s} {n[a, s]}/12" for s in NEW for a in ARMS) + ". Seed 2024 = E1 (`e1.md`), not used by the claims.\n",
         "Held-out measured ID RIRs, clamped metadata, 20 clips per RIR, SNR 20 dB, evaluation seed 42; judged step 5 000. r = within-microphone r (per-RIR medians).\n",
         "## Per seed (E1 framework criteria, descriptive)\n", md(S, sc) if len(S) else "(none yet)", "",
         "## Per unit: within-mic r per seed\n", md(U, uc), "",
         f"Median range of r over units (run-to-run noise, units with all three seeds): " + ", ".join(f"{a} {U[f'{a}_range'].median():.2f}" for a in ARMS if U[f'{a}_range'].notna().any()) + ".\n"]
    for s in NEW:
        cols = [("unit", "unit", None), ("RIRs", "n_rirs", None)] + [x for a in ARMS for x in ((f"{a} correct", f"{a}_correct", None), (f"{a} r", f"{a}_r", "+.2f"), (f"{a} raw", f"{a}_raw", ".1f"), (f"{a} fidelity", f"{a}_fidelity", None),
                                                                                         (f"{a} memo raw", f"{a}_memo_raw", ".1f"), (f"{a} guard", f"{a}_synth", ".2f"))]
        o += [f"## Seed {s}, step 5 000\n", md(T[s], cols), "", f"Step 2 500 (monitoring only): r " + ", ".join(
            f"{a} " + " ".join(f"{x:+.2f}" for x in T0[s][f"{a}_r"]) for a in ARMS if f"{a}_r" in T0[s]) + "\n"]
    o += ["## Claims (new seeds only)\n", "```json", json.dumps(C, indent=1), "```", ""]
    body = "\n".join(o)
    (REP / "e1_seeds_interim.md").write_text(body)
    return T, C, U, S, body


# ------------------------------------------------------------------------------------------------------- final report
def final():
    T, C, U, S, body = tables(final=True)
    assert C["complete"], "not all 48 new-seed units are in"
    c1, c2 = C["claim1"], C["claim2"]
    r = c2["reversals"]
    P = []
    zs = lambda k, key: E1_RES(k, "locked", 0)[key]["pooled"]  # noqa: E731

    def pool(rows):
        n = sum(x["n_clips"] for x in rows)
        return {q: sum(x[q] * x["n_clips"] for x in rows) / n for q in ("raw_mae_deg", "edge_fraction")}
    for name, get in [("locked model, zero-shot", lambda k: zs(k, "heldout")), ("locked model on the HT twins (ceiling)", lambda k: zs(k, "teacher_twin"))]:
        p = pool([get(f["fold"]) for f in folds()])
        P.append(dict(what=name, raw=p["raw_mae_deg"], edge=p["edge_fraction"]))
    c = [E1_RES(f["fold"], "locked", 0)["trainsrc_const"]["pooled"] for f in folds()]
    P.append(dict(what="training-source constant", raw=sum(x["raw_mae_deg"] * x["n_rirs"] for x in c) / sum(x["n_rirs"] for x in c)))
    for a in ARMS:
        p = pool([res(f["fold"], a, STEPS, s)["heldout"]["pooled"] for f in folds() for s in ALL])
        rr = pd.concat([T[s][f"{a}_r"] for s in ALL])
        P.append(dict(what=f"arm {a}, seeds 2024-2026", raw=p["raw_mae_deg"], edge=p["edge_fraction"], r=float(rr.mean()),
                      correct=f"{int(sum(T[s][f'{a}_correct'].astype(bool).sum() for s in ALL))}/36", rev=f"{int((rr <= REV).sum())}/36"))
    P = pd.DataFrame(P)
    pc = [("", "what", None), ("raw (°)", "raw", ".1f"), ("edge", "edge", ".3f"), ("mean r", "r", "+.3f"), ("units correct", "correct", None), ("reversals", "rev", None)]
    runs = ", ".join(f"e1s-f{f['fold']}-{a}-s{s}" for s in NEW for f in folds() for a in ARMS)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    top = ["# E1 seed replicates (stage 4b): training seeds 2025 and 2026\n",
           "Plan: `EXPERIMENTS_ID_DISTILL.md`, stage 4b (amendments C1, C2). Claims judged on the two new seeds only, at step 5 000, with the rules coded in `scripts/id_distill/e1_seeds.py` before any result.\n",
           "## Claims\n",
           f"- **Claim 1 (D better than L): {c1['verdict']}.** D's seed-mean r higher in {c1['units_D_higher']} of 12 units, L's in {c1['units_L_higher']}; mean (D − L) {c1['mean_difference']:+.3f} (needed: ≥ 9 units and ≥ +0.2).",
           f"- **Claim 2 (D reverses less than L): {c2['verdict']}.** Reversals (r ≤ −0.5) of 24 runs: D {c2['total']['D']} (s2025 {r['D']['2025']}, s2026 {r['D']['2026']}), L {c2['total']['L']} (s2025 {r['L']['2025']}, s2026 {r['L']['2026']}); "
           "needed: D ≤ L / 2, L ≥ 4, D < L in each seed.", "",
           "## Pooled over all three seeds (descriptive)\n", "Clip-level means over all held-out RIRs of the six folds and three seeds; r over 36 unit-runs.\n", md(P, pc), "",
           f"Median per-unit range of r over the three seeds (run-to-run noise): " + ", ".join(f"{a} {U[f'{a}_range'].median():.2f}" for a in ARMS) + ".\n"]
    tail = ["## Runs, commands, commit\n", f"- W&B project `rec-rir-localization`, group `id-distill`: {runs}. Seed 2024: the E1 runs (`e1.md`).",
            "- Training: as E1 (`train_distill.py --arm {D,L} ... --steps 5000 --ckpt-every 2500 --sigma <EXP>/sigma_HT.pt`) plus `--seed 2025` / `--seed 2026`; queue `scripts/id_distill/e1_seeds.py queue`, one run per GPU on 2× RTX 6000 Ada. "
            "Runs: `/storage/reie/experiments/id-distill/e1-seeds/f<k>/<arm>-s<seed>/`.", f"- Report generated at commit {commit} (`e1_seeds.py final`).", ""]
    (REP / "e1_seeds.md").write_text("\n".join(top) + "\n" + body + "\n".join(tail))
    print("\n".join(top))


# ------------------------------------------------------------------------------------------------------- queue
def report(k, arm, seed):
    from eval_distill import git_push, status_line
    d = rd(k, arm, seed)
    for s in (EVERY, STEPS):
        r = evaluate(k, arm, d / f"ckpt/step{s}.tar", d / f"evals/step{s}")
    lock = open(E1 / ".report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    T, C, *_ = tables()
    t = T[seed].set_index("array")[lambda x: x.fold == k]; h = r["heldout"]
    status_line(f"E1 seeds f{k} {arm} seed {seed} (held out {'+'.join(r['heldout_sources'])}) step {STEPS}: " + "; ".join(
        f"{u} {'correct' if h[u]['unit_correct'] else 'NOT correct'}, r {h[u]['within_mic_r']:+.2f} (seed 2024 {T[2024].set_index('unit').loc[f'f{k}-{u}', f'{arm}_r']:+.2f}), raw {h[u]['raw_mae_deg']:.1f} "
        f"(constant {t.const_raw[u]:.1f})" for u in UNITS) + f"; memo raw {r['train_memo']['pooled']['raw_mae_deg']:.1f}; synthetic guard {r['synth_1000']['angle_mae_deg']:.2f}.")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "e1_seeds_interim.md", REP / "e1_seeds"], f"id-distill E1 seeds: f{k} {arm} s{seed} evaluated")
    print("evaluated and reported", flush=True)


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    gpus, info, mutex = os.environ.get("E1_GPUS", "0 1").split(), {f["fold"]: f for f in folds()}, threading.Lock()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    todo, tries = [(f["fold"], a, s) for s in NEW for f in folds() for a in ARMS], {}

    def train(k, arm, seed, env, gpu):
        d = rd(k, arm, seed)
        if d.exists():
            o = d.parent / "_interrupted"; o.mkdir(exist_ok=True); d.rename(o / f"{d.name}-{int(time.time())}")
        d.mkdir(parents=True)
        n = len(list((d.parent / "_interrupted").glob(f"{d.name}-*")))
        f = info[k]
        (d / "fold_info.json").write_text(json.dumps({"id_distill": "E1 seeds (stage 4b)", "fold": k, "seed": seed, "heldout_sources": f["heldout"], "train_sources": f["train"], "filtered_train_pairs": f["kept_by_source_array"],
                                                      "clamped_metadata": "height >= 2.5 m, RT60 >= 0.2 s", "teacher_input": "HT twin", "judged_step": STEPS, "wandb_group": "id-distill", "attempt": n + 1}, indent=1))
        name = f"e1s-f{k}-{arm}-s{seed}"
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--id", name + (f"-r{n + 1}" if n else ""), "--group", "id-distill", "--step0", str(E1 / f"f{k}/step0/results.json"), "--follow",
                                 "--tags", "id-distill", "e1-seeds", f"fold-{k}", f"arm-{arm}", f"seed-{seed}", "--notes", f"E1 seed replicate: fold {k}, arm {arm}, seed {seed}. Plan: reports/id-distill/EXPERIMENTS_ID_DISTILL.md stage 4b"],
                                cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        log(f"f{k} {arm} s{seed}: training on GPU {gpu}")
        with open(d / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", arm, "--pairs", str(E1 / f"f{k}/pairs_train.csv"), "--heldout", *f["heldout"], "--allow-s8", "--steps", str(STEPS), "--ckpt-every", str(EVERY),
                                "--sigma", str(EXP / "sigma_HT.pt"), "--seed", str(seed), "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"], cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (d / "DONE").exists():
            return True
        sync.terminate(); log(f"f{k} {arm} s{seed}: training stopped, exit {c}")
        with mutex:
            again = tries.get((k, arm, seed), 0) == 0; tries[k, arm, seed] = 1
            if again:
                todo.append((k, arm, seed))
        status_line(f"E1 seeds f{k} {arm} s{seed}: training BLOCKED (exit {c}, see {d}/train.log); " + ("rerun at the end." if again else "second failure, left."))
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"id-distill E1 seeds: f{k} {arm} s{seed} blocked")
        return False

    def worker(gpu):
        env, ev = env_for(gpu), None
        while True:
            with mutex:
                if not todo:
                    break
                k, arm, seed = todo.pop(0)
            d = rd(k, arm, seed)
            if not (d / "DONE").exists() and not train(k, arm, seed, env, gpu):
                continue
            if all(res(k, arm, s, seed) for s in (EVERY, STEPS)):
                continue
            if ev:
                ev.wait()
            ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/id_distill'); sys.path.insert(0, 'scripts/distill'); import e1_seeds; e1_seeds.report({k}, {arm!r}, {seed})"], cwd=REPO, env=env,
                                  stdout=open(d / "eval.log", "a"), stderr=subprocess.STDOUT)
            log(f"f{k} {arm} s{seed}: trained, evaluation started on GPU {gpu}")
        if ev:
            ev.wait()
        log(f"GPU {gpu}: no runs left")

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [(f["fold"], a, s) for s in NEW for f in folds() for a in ARMS if not res(f["fold"], a, STEPS, s)]
    log(f"chain done; runs without a final evaluation: {left}")


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "scripts/distill"))
    {"queue": queue, "tables": tables, "final": final}[sys.argv[1]]()
