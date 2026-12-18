#!/usr/bin/env python3
"""ID-distill stage 5: E2, new rooms (exploratory, no verdict). EXPERIMENTS_ID_DISTILL.md stage 5 with amendment C3.

  data    per fold (C236, L212 held out): <EXP>/e2/<fold>/pairs_train.csv = the 468 filtered dEchorate HT pairs of stage 3 (group dechorate) +
          the BUT ID pairs of the other BUT rooms (group but) after the same training filter (locked model's per-RIR median error on the
          twin > 20 deg, stage 1 zero-shot predictions: 20 clips, SNR 20 dB, seed 42; and the 3 BUT pairs of stage1/tables.md T6).
          BUT pairs = the stored but-all pair files: their twin is the unchanged `exact` twin and outside T6 its strongest peak is the
          direct sound (stage 1), so anchoring at the direct-sound sample gives the stored pairs; every BUT ID value is inside the corpus
          range, so nothing is clamped.
          trees /storage/reie/data/id-distill-eval/e2/<fold>/{heldout, heldout_swap, train}; reports/id-distill/e2_folds.json
  refs    <EXP>/e2/<fold>/step0/results.json: locked model zero-shot on the held-out measured RIRs and on their twins (stage 1 predictions),
          training-label constant, synthetic guard (E1 step 0)
  queue   4 runs (C236 D, C236 L, L212 D, L212 L), one per GPU, seed 2024; real half of every batch 50 % dEchorate / 50 % BUT
          (train_distill.py --balance group); waits for the stage 4b chain to finish first
  tables  reports/id-distill/e2.md (descriptive)

Metadata swap: each held-out RIR gets the room metadata (RT60, room size, volume) of a training room drawn with rng(42 + RIR index)
uniformly from the fold's training rooms (dEchorate counts as one room), taken from a training RIR of that room drawn the same way;
microphone and source positions (and so the labels) stay.
"""
from __future__ import annotations

import fcntl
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage3 import EXP, MEAS, REPO  # noqa: E402

for p in (REPO, REPO / "scripts/distill"):
    sys.path.insert(0, str(p))
PY = sys.executable
E2, TREES, REP = EXP / "e2", Path("/storage/reie/data/id-distill-eval/e2"), REPO / "reports/id-distill"
BUT_TREE, BUT_PAIRS = Path("/storage/reie/data/but-all"), Path("/storage/reie/data/twin-adapt-pairs/but-all/index.csv")
FOLDS, ARMS, STEPS, EVERY, THR = ("VUT_FIT_C236", "VUT_FIT_L212"), ("D", "L"), 5000, 2500, 20.0
short = lambda room: room.replace("VUT_FIT_", "")  # noqa: E731


# ------------------------------------------------------------------------------------------------------- data
def but_pairs():
    ids = pd.read_csv(REPO / "reports/id-distill/stage1/id_rirs.csv", keep_default_na=False)
    b = ids[ids.dataset == "BUT"].copy()
    z = pd.read_csv(EXP / "zeroshot/zeroshot_per_rir.csv")
    z = z[(z.dataset == "BUT") & (z.input == "twin")].set_index("rel")
    st = pd.read_csv(BUT_PAIRS).set_index("rel")
    assert len(b) == 37 and b.rel.isin(z.index).all() and b.rel.isin(st.index).all() and not st.loc[b.rel].excluded.any()
    b["angle_deg"], b["radius_m"] = b.rel.map(z.gt_angle), b.rel.map(z.gt_dist)
    assert (b.angle_deg - b.angle.astype(float)).abs().max() <= 1.0
    b["teacher_pred"] = b.rel.map(z.pred_angle); b["teacher_err"] = (b.teacher_pred - b.angle_deg).abs()
    b["drop_teacher"] = b.teacher_err > THR
    b["drop_t6"] = b.twin_peak_minus_direct_samples.astype(float).abs() > 2
    assert b.drop_t6.sum() == 3
    b["kept"] = ~(b.drop_teacher | b.drop_t6)
    for c in ("name", "twin_path", "meas_wav", "p_meas", "p_twin", "shift_samples"):
        b[c] = b.rel.map(st[c])
    for p in b.twin_path:
        d = np.load(p)
        assert d["room_sz"][2] >= 2.5 and float(d["RT60"]) >= .2, p  # inside the corpus range: no clamping
    b["group"], b["dataset"] = "but", "BUT"
    return b


def data():
    b = but_pairs()
    d = pd.read_csv(EXP / "pairs_all.csv")
    d = d[d.kept].assign(group="dechorate", dataset="dEchorate")
    assert len(d) == 468
    cols = ["rel", "name", "dataset", "group", "room", "mic", "source", "twin_path", "meas_wav", "angle_deg", "radius_m", "teacher_err", "p_meas", "p_twin", "shift_samples"]
    b[cols + ["drop_teacher", "drop_t6", "kept"]].to_csv(EXP / "e2_but_pairs_all.csv", index=False)
    out = {"teacher": "locked best.tar on the BUT twin (stage 1 zero-shot, per-RIR median of 20 clips, SNR 20 dB, seed 42)", "threshold_deg": THR,
           "but_id": b.groupby("room").size().to_dict(), "but_dropped_teacher": b[b.drop_teacher].rel.tolist(), "but_dropped_t6": b[b.drop_t6].rel.tolist(), "folds": []}
    for room in FOLDS:
        tr = pd.concat([d[cols], b[b.kept & (b.room != room)][cols]], ignore_index=True).sort_values(["group", "name"]).reset_index(drop=True)
        h = b[b.room == room]
        o = E2 / short(room); o.mkdir(parents=True, exist_ok=True)
        tr.to_csv(o / "pairs_train.csv", index=False)
        # trees
        for name, rows in (("heldout", h), ("train", tr)):
            for r in rows.itertuples():
                src = (MEAS if r.dataset == "dEchorate" else BUT_TREE) / r.rel
                q = TREES / short(room) / name / r.rel; q.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / "rotated_metadata.json", q / "rotated_metadata.json")
                if not (q / "RIR").exists():
                    os.symlink((src / "RIR").resolve(), q / "RIR")
        rooms = sorted(set(tr[tr.group == "but"].room)) + ["dEchorate"]
        swaps = []
        for i, r in enumerate(h.sort_values("rel").itertuples()):
            rng = np.random.default_rng(42 + i)
            dr = rooms[int(rng.integers(len(rooms)))]
            pool = tr[(tr.group == "dechorate") if dr == "dEchorate" else (tr.room == dr)].sort_values("rel")
            don = pool.rel.iloc[int(rng.integers(len(pool)))]
            dm = json.loads((TREES / short(room) / "train" / don / "rotated_metadata.json").read_text())["rotated"]
            q = TREES / short(room) / "heldout_swap" / r.rel; q.mkdir(parents=True, exist_ok=True)
            m = json.loads((BUT_TREE / r.rel / "rotated_metadata.json").read_text())
            for k in ("RT60", "room_sz_x", "room_sz_y", "room_sz_z", "volume"):
                m["rotated"][k] = dm[k]
            m["rotated"]["metadata_swap_donor"] = don
            (q / "rotated_metadata.json").write_text(json.dumps(m, indent=1))
            if not (q / "RIR").exists():
                os.symlink((BUT_TREE / r.rel / "RIR").resolve(), q / "RIR")
            swaps.append({"rel": r.rel, "donor_room": dr, "donor_rir": don})
        out["folds"].append({"fold": short(room), "heldout_room": room, "test_rirs": len(h), "test_positions": int(h.mic.nunique()), "test_sources": sorted(h.source.unique()),
                             "train_pairs": {"dechorate": int((tr.group == "dechorate").sum()), **{k: int(v) for k, v in tr[tr.group == "but"].room.value_counts().sort_index().items()}},
                             "but_dropped_in_training_rooms": b[(b.room != room) & ~b.kept].rel.tolist(), "metadata_swap": swaps})
        print(short(room), "test", len(h), "| train", out["folds"][-1]["train_pairs"])
    (REP / "e2_folds.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------------- evaluation
def preds(csv, root):
    df = pd.read_csv(csv)
    rel = df.rir_path.map(lambda p: Path(p).parts[-5:-2])
    df["room"], df["mic"], df["source"] = zip(*rel)
    return df


def unit(df):
    from big_metrics import order_and_within
    from scripts.twin_adapt.eval_ckpt import block
    r = {k: v for k, v in block(df).items() if not k.startswith("const_")}
    r.update(order_and_within(df))
    r["n_rirs"], r["n_clips"] = int(df.rir_path.nunique()), len(df)
    r["unit_correct"] = bool(r["pair_order_acc"] > .5) if r["n_pairs_compared"] else None
    return r


def by_dataset(df):
    return {k: unit(v) for k, v in df.assign(ds=np.where(df.room.str.startswith("dEchorate"), "dEchorate", "BUT")).groupby("ds")} | {"pooled": unit(df)}


def label_const(df, f):
    tr = pd.read_csv(E2 / f / "pairs_train.csv")
    ca, cr = float(tr.angle_deg.median()), float(tr.radius_m.median())
    g = df.groupby("rir_path").agg(t=("gt_angle_deg", "first"), tr=("gt_radius_m", "first"))
    return {"angle_deg": ca, "radius_m": cr, "raw_mae_deg": float((g.t - ca).abs().mean()), "dist_mae_m": float((g.tr - cr).abs().mean()), "n_rirs": len(g)}


def refs():
    z = pd.read_csv(EXP / "zeroshot/zeroshot_per_rir.csv")  # only to check RIR sets
    guard = json.loads((EXP / "e1/f1/step0/results.json").read_text())["synth_1000"]
    for room in FOLDS:
        f = short(room)
        r = {"arm": "locked", "fold": f, "synth_1000": guard}
        for kind in ("meas", "twin"):
            df = preds(EXP / f"zeroshot/but_{kind}/per_entry_preds.csv", None)
            df = df[df.room == room]
            assert df.rir_path.nunique() == len(z[(z.dataset == "BUT") & (z.input == kind) & z.rel.str.startswith(room + "/")]) and (df.groupby("rir_path").size() == 20).all()
            r["heldout" if kind == "meas" else "teacher_twin"] = unit(df)
            if kind == "meas":
                r["label_const"] = label_const(df, f)
        o = E2 / f / "step0"; o.mkdir(parents=True, exist_ok=True); (o / "results.json").write_text(json.dumps(r, indent=1, default=float))
        print(f, {k: (round(r[k]["raw_mae_deg"], 1), round(r[k].get("within_mic_r", float("nan")), 2)) for k in ("heldout", "teacher_twin", "label_const")})


def evaluate(f, arm, ckpt, out, dev="cuda:0"):
    from big_eval import dech
    from eval_distill import synth
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    r = json.loads(rp.read_text()) if rp.exists() else {}
    r.update(arm=arm, fold=f, ckpt=str(ckpt))
    save = lambda: rp.write_text(json.dumps(r, indent=1, default=float))  # noqa: E731
    n = json.loads((REP / "e2_folds.json").read_text())
    n = next(x for x in n["folds"] if x["fold"] == f)
    if "heldout" not in r:
        d = preds(dech(ckpt, TREES / f / "heldout", out / "heldout", "normal", dev), None)
        assert d.rir_path.nunique() == n["test_rirs"] and (d.groupby("rir_path").size() == 20).all()
        r["heldout"], r["label_const"] = unit(d), label_const(d, f); save()
    if "metaswap" not in r:
        d = preds(dech(ckpt, TREES / f / "heldout_swap", out / "metaswap", "normal", dev), None)
        r["metaswap"] = unit(d); r["metaswap"]["n_rirs_evaluated"] = int(d.rir_path.nunique()); save()
    if "train_memo" not in r:
        r["train_memo"] = by_dataset(preds(dech(ckpt, TREES / f / "train", out / "train", "normal", dev, clips=5), None)); save()
    if "synth_1000" not in r:
        r["synth_1000"] = synth("L", ckpt, dev, 1000); save()
    return r


def res(f, arm, step=STEPS):
    p = E2 / f / ("step0" if arm == "locked" else f"{arm}/evals/step{step}") / "results.json"
    r = json.loads(p.read_text()) if p.exists() else None
    return r if r and "synth_1000" in r else None


# ------------------------------------------------------------------------------------------------------- report
def tables():
    rows = []
    for room in FOLDS:
        f = short(room); z = res(f, "locked")
        for who, step in [("locked", 0)] + [(a, s) for a in ARMS for s in (EVERY, STEPS)]:
            r = res(f, who, step)
            if r is None:
                continue
            h = r["heldout"] if who != "locked" else z["heldout"]
            row = dict(fold=f, model="zero-shot (locked)" if who == "locked" else f"{who} step {step}", rirs=h["n_rirs"], correct=h["unit_correct"], order=h["pair_order_acc"], pairs=h["n_pairs_compared"],
                       r=h["within_mic_r"], raw=h["raw_mae_deg"], raw_rir=h["raw_mae_deg_rir_median"], fold_err=h["fold_mae_deg"], dist=h["dist_mae_m"], edge=h["edge_fraction"],
                       const_raw=z["label_const"]["raw_mae_deg"], const_dist=z["label_const"]["dist_mae_m"], zs_raw=z["heldout"]["raw_mae_deg"], zs_r=z["heldout"]["within_mic_r"],
                       twin_raw=z["teacher_twin"]["raw_mae_deg"], twin_r=z["teacher_twin"]["within_mic_r"], guard=r["synth_1000"]["angle_mae_deg"])
            if who != "locked":
                row.update(swap_raw=r["metaswap"]["raw_mae_deg"], swap_r=r["metaswap"]["within_mic_r"], memo_dech=r["train_memo"]["dEchorate"]["raw_mae_deg"], memo_but=r["train_memo"]["BUT"]["raw_mae_deg"])
            rows.append(row)
    t = pd.DataFrame(rows)
    (REP / "e2").mkdir(exist_ok=True); t.to_csv(REP / "e2/table.csv", index=False, float_format="%.4f")
    return t


def write_md(final=False):
    from e1 import md
    t = tables()
    fj = json.loads((REP / "e2_folds.json").read_text())
    j = t[t.model.str.contains("step 5000")]
    lines = []
    for r in j.itertuples():
        lines.append(f"- **{r.fold}, arm {r.model.split()[0]}:** held-out sources ordered {'correctly' if r.correct else 'NOT correctly'} (order accuracy {r.order:.2f} over {r.pairs} pairs), "
                     f"within-mic r {r.r:+.2f} (zero-shot {r.zs_r:+.2f}, twin {r.twin_r:+.2f}); raw {r.raw:.1f}° against the training-label constant {r.const_raw:.1f}° and zero-shot {r.zs_raw:.1f}° "
                     f"({'below' if r.raw < r.const_raw else 'not below'} the constant, {'below' if r.raw < r.zs_raw else 'not below'} zero-shot); synthetic guard {r.guard:.2f}°.")
    cols = [("fold", "fold", None), ("model", "model", None), ("RIRs", "rirs", None), ("ordered correctly", "correct", None), ("order acc", "order", ".2f"), ("pairs", "pairs", None), ("within-mic r", "r", "+.2f"),
            ("raw (°)", "raw", ".1f"), ("raw, RIR median", "raw_rir", ".1f"), ("folded", "fold_err", ".1f"), ("distance (m)", "dist", ".2f"), ("edge", "edge", ".2f"), ("constant raw", "const_raw", ".1f"),
            ("constant distance", "const_dist", ".2f"), ("twin raw (ceiling)", "twin_raw", ".1f"), ("metadata swap raw", "swap_raw", ".1f"), ("swap r", "swap_r", "+.2f"), ("memo raw dEchorate", "memo_dech", ".1f"),
            ("memo raw BUT", "memo_but", ".1f"), ("guard", "guard", ".2f")]
    fl = "\n".join(f"- {f['fold']}: {f['test_rirs']} held-out RIRs at {f['test_positions']} microphone positions (sources {', '.join(f['test_sources'])}); training pairs {f['train_pairs']}; "
                   f"BUT pairs dropped in the training rooms: {', '.join(f['but_dropped_in_training_rooms']) or 'none'}." for f in fj["folds"])
    o = ["# E2: new rooms (exploratory, no verdict)\n" if final else "# E2: interim\n",
         "Plan: `EXPERIMENTS_ID_DISTILL.md` stage 5 with amendment C3. Teacher and start: locked `best.tar`; training seed 2024; 5 000 steps, effective batch 4; real half of every batch 50 % dEchorate pairs / 50 % BUT pairs of the fold's training rooms. "
         "Evaluation: held-out room's measured ID RIRs, 20 clips per RIR, SNR 20 dB, seed 42. Units: one per fold. Reported without a verdict.\n",
         "## Per fold and arm (step 5 000)\n", "\n".join(lines) or "(no run finished yet)", "",
         "## All numbers\n", "Zero-shot = locked model on the measured RIRs; twin = locked model on their `exact` twins (stage 1 predictions); constant = median of all the fold's training labels; metadata swap = room metadata of another training room "
         "(fixed seeded choice, `e2_folds.json`); memo = training pairs, 5 clips; guard = first 1 000 synthetic test clips (locked 19.26°).\n", md(t, cols), "",
         "## Data\n", fl,
         f"- Training filter (as E1): BUT pairs dropped for teacher error > 20°: {', '.join(fj['but_dropped_teacher'])}; T6: {', '.join(fj['but_dropped_t6'])}. The dEchorate part is the 468 filtered HT pairs of stage 3.",
         "- BUT pairs are the stored `but-all` pair files (unchanged `exact` twins; outside T6 their strongest peak is the direct sound, so anchoring at the direct-sound sample gives the same pairs); all BUT ID values are inside the corpus range, so no clamping.",
         "", "## Runs and commands\n", "- W&B group `id-distill`: " + ", ".join(f"e2-{short(r)}-{a}" for r in FOLDS for a in ARMS) + ".",
         "- `scripts/id_distill/e2.py data refs queue`; training `train_distill.py --arm {D,L} --pairs <EXP>/e2/<fold>/pairs_train.csv --heldout --allow-s8 --balance group --steps 5000 --ckpt-every 2500 --sigma <EXP>/sigma_HT.pt` (seed 2024).", ""]
    (REP / ("e2.md" if final else "e2_interim.md")).write_text("\n".join(o))
    return lines


def report(f, arm):
    from eval_distill import git_push, status_line
    d = E2 / f / arm
    for s in (EVERY, STEPS):
        r = evaluate(f, arm, d / f"ckpt/step{s}.tar", d / f"evals/step{s}")
    lock = open(EXP / "e1/.report.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
    write_md()
    z, h = res(f, "locked"), r["heldout"]
    status_line(f"E2 {f} {arm} (held-out room, {h['n_rirs']} RIRs) step {STEPS}: ordered {'correctly' if h['unit_correct'] else 'NOT correctly'} (order {h['pair_order_acc']:.2f}), r {h['within_mic_r']:+.2f} "
                f"(zero-shot {z['heldout']['within_mic_r']:+.2f}, twin {z['teacher_twin']['within_mic_r']:+.2f}), raw {h['raw_mae_deg']:.1f} (label constant {z['label_const']['raw_mae_deg']:.1f}, zero-shot {z['heldout']['raw_mae_deg']:.1f}, "
                f"twin {z['teacher_twin']['raw_mae_deg']:.1f}); metadata swap raw {r['metaswap']['raw_mae_deg']:.1f}; memo raw dEchorate {r['train_memo']['dEchorate']['raw_mae_deg']:.1f}, BUT {r['train_memo']['BUT']['raw_mae_deg']:.1f}; "
                f"synthetic guard {r['synth_1000']['angle_mae_deg']:.2f}.")
    git_push([REPO / "reports/twin-adapt/STATUS.md", REP / "e2_interim.md", REP / "e2"], f"id-distill E2: {f} {arm} evaluated")
    print("evaluated and reported", flush=True)


def queue():
    from cv_queue import env_for
    from eval_distill import git_push, status_line
    wait = EXP / "e1-seeds/watchdog/chain.log"
    while wait.exists() and "chain done" not in wait.read_text():
        time.sleep(120)
    gpus, mutex = os.environ.get("E1_GPUS", "0 1").split(), threading.Lock()
    log = lambda m: print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)  # noqa: E731
    todo, tries = [(short(r), a) for r in FOLDS for a in ARMS], {}

    def train(f, arm, env, gpu):
        d = E2 / f / arm
        if d.exists():
            o = d.parent / "_interrupted"; o.mkdir(exist_ok=True); d.rename(o / f"{arm}-{int(time.time())}")
        d.mkdir(parents=True)
        n = len(list((d.parent / "_interrupted").glob(f"{arm}-*"))) if (d.parent / "_interrupted").exists() else 0
        fi = next(x for x in json.loads((REP / "e2_folds.json").read_text())["folds"] if x["fold"] == f)
        (d / "fold_info.json").write_text(json.dumps({"id_distill": "E2", "fold": f, "heldout_room": fi["heldout_room"], "train_pairs_by_room": fi["train_pairs"], "real_batch_balance": "50 % dEchorate / 50 % BUT (amendment C3)",
                                                      "teacher_input": "dEchorate: HT twin; BUT: exact twin", "judged_step": STEPS, "wandb_group": "id-distill", "attempt": n + 1}, indent=1))
        name = f"e2-{f}-{arm}"
        sync = subprocess.Popen([PY, "scripts/distill/wandb_sync.py", "--run", str(d), "--name", name, "--id", name + (f"-r{n + 1}" if n else ""), "--group", "id-distill", "--step0", str(E2 / f / "step0/results.json"), "--follow",
                                 "--tags", "id-distill", "e2", f"fold-{f}", f"arm-{arm}", "--notes", f"E2 fold {f} (held-out room), arm {arm}. Plan: reports/id-distill/EXPERIMENTS_ID_DISTILL.md stage 5"],
                                cwd=REPO, env=env, stdout=open(d / "wandb_sync.log", "a"), stderr=subprocess.STDOUT)
        log(f"{f} {arm}: training on GPU {gpu}")
        with open(d / "train.log", "a") as lf:
            c = subprocess.run([PY, "scripts/distill/train_distill.py", "--arm", arm, "--pairs", str(E2 / f / "pairs_train.csv"), "--heldout", "--allow-s8", "--balance", "group", "--steps", str(STEPS), "--ckpt-every", str(EVERY),
                                "--sigma", str(EXP / "sigma_HT.pt"), "--seed", "2024", "--extra-info", str(d / "fold_info.json"), "--out", str(d), "--device", "cuda:0"], cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if c == 0 and (d / "DONE").exists():
            return True
        sync.terminate(); log(f"{f} {arm}: training stopped, exit {c}")
        with mutex:
            again = tries.get((f, arm), 0) == 0; tries[f, arm] = 1
            if again:
                todo.append((f, arm))
        status_line(f"E2 {f} {arm}: training BLOCKED (exit {c}, see {d}/train.log); " + ("rerun at the end." if again else "second failure, left."))
        git_push([REPO / "reports/twin-adapt/STATUS.md"], f"id-distill E2: {f} {arm} blocked")
        return False

    def worker(gpu):
        env, ev = env_for(gpu), None
        while True:
            with mutex:
                if not todo:
                    break
                f, arm = todo.pop(0)
            d = E2 / f / arm
            if not (d / "DONE").exists() and not train(f, arm, env, gpu):
                continue
            if all(res(f, arm, s) for s in (EVERY, STEPS)):
                continue
            if ev:
                ev.wait()
            ev = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, 'scripts/id_distill'); import e2; e2.report({f!r}, {arm!r})"], cwd=REPO, env=env, stdout=open(d / "eval.log", "a"), stderr=subprocess.STDOUT)
            log(f"{f} {arm}: trained, evaluation started on GPU {gpu}")
        if ev:
            ev.wait()
        log(f"GPU {gpu}: no runs left")

    log("stage 4b chain done; E2 starts")
    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [(short(r), a) for r in FOLDS for a in ARMS if not res(short(r), a)]
    log(f"chain done; runs without a final evaluation: {left}")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        {"data": data, "refs": refs, "queue": queue, "tables": lambda: print("\n".join(write_md())), "final": lambda: print("\n".join(write_md(final=True)))}[c]()
