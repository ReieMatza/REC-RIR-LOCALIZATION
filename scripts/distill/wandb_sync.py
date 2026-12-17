"""Mirror a distillation run (pilot D/L/Dfilm or D-big/L-big) into Weights & Biases, without touching training.

Reads what the run already writes and uploads it:
  <run>/run_info.json                   -> wandb config (arguments, pairs, loss weights, commit)
  <run>/log/metrics.jsonl               -> train/* (every loss term, per group, lr, grad norms; x-axis train/step)
  <step0>/results.json                  -> eval/* at eval/step = 0 (the locked model = starting point)
  <run>/evals/step<N>/results.json      -> eval/* at eval/step = N, every numeric entry flattened
                                           (e.g. eval/E1_normal/all/raw_mae_deg, eval/meas_normal/T3/pair_order_acc)
At the end: summary = last-step results, an artifact with all results.json files, run_info.json and train.log.

State is kept in <run>/wandb_sync_state.json (metrics lines and checkpoint steps already sent), and the W&B run id is
fixed per run, so restarting this script resumes the same W&B run without duplicating points.

Usage (repo root; WANDB_API_KEY in the environment):
  python scripts/distill/wandb_sync.py --run /storage/reie/experiments/distill-big/D --name distill-big-D \
      --group distill-big --step0 /storage/reie/experiments/distill-big/step0/results.json --follow
Without --follow it uploads what exists and finishes (used to back-fill finished runs).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import wandb

PROJECT_NAME = "rec-rir-localization"


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k)))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix] = d
    return out


def complete(res: dict, full: bool) -> bool:
    """A checkpoint counts as evaluated once its synthetic guard is in (pilot: E6_synth_1000, big: synth_1000);
    the full-evaluation checkpoint also needs the n = 5000 synthetic number."""
    keys = ("E6_synth_5000", "synth_5000") if full else ("E6_synth_1000", "synth_1000")
    return any(k in res for k in keys)


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None  # missing, or being written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--id", default=None, help="W&B run id (default: from --name); a rerun of an interrupted run needs its own id")
    ap.add_argument("--group", required=True)
    ap.add_argument("--step0", required=True, help="results.json of the locked model (step 0)")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--notes", default="")
    ap.add_argument("--follow", action="store_true", help="keep polling until training and all evaluations are done")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--max-wait-h", type=float, default=24.0, help="give up following after this long")
    a = ap.parse_args()

    run_dir = Path(a.run)
    state_p = run_dir / "wandb_sync_state.json"
    state = read_json(state_p) or {"metrics_lines": 0, "eval_steps": []}
    info = read_json(run_dir / "run_info.json") or {}
    total = int(info.get("steps", 0)) if str(info.get("steps", "")).isdigit() else None
    step0_full = "synth_5000" in (read_json(Path(a.step0)) or {}) or "E6_synth_5000" in (read_json(Path(a.step0)) or {})

    run_id = re.sub(r"[^a-zA-Z0-9_-]", "-", a.id or a.name)
    wb = wandb.init(project=PROJECT_NAME, id=run_id, name=a.name, group=a.group, tags=a.tags, notes=a.notes,
                    config=info, resume="allow", dir=str(run_dir), job_type="train")
    wb.define_metric("train/step")
    wb.define_metric("train/*", step_metric="train/step")
    wb.define_metric("eval/step")
    wb.define_metric("eval/*", step_metric="eval/step")

    def send_eval(step: int, res: dict):
        row = {f"eval/{k}": v for k, v in flatten(res).items()}
        row["eval/step"] = step
        wb.log(row)
        state["eval_steps"].append(step)
        print(f"eval step {step}: {len(row)} values", flush=True)

    t0 = time.time()
    while True:
        # step 0 (locked model)
        if 0 not in state["eval_steps"]:
            r0 = read_json(Path(a.step0))
            if r0 is not None and complete(r0, full=False):
                send_eval(0, r0)
        # training metrics
        mp = run_dir / "log" / "metrics.jsonl"
        if mp.exists():
            lines = mp.read_text().splitlines()
            new = lines[state["metrics_lines"]:]
            # the last line may be half written while training runs: only take lines that parse
            sent = 0
            for ln in new:
                try:
                    m = json.loads(ln)
                except json.JSONDecodeError:
                    break
                row = {f"train/{k}": v for k, v in flatten(m).items() if k != "step"}
                row["train/step"] = m["step"]
                wb.log(row)
                sent += 1
            state["metrics_lines"] += sent
        # checkpoint evaluations, in step order; a later step waits for the earlier ones
        ev = run_dir / "evals"
        steps = sorted(int(p.name[4:]) for p in ev.glob("step*") if p.name[4:].isdigit()) if ev.exists() else []
        for st in steps:
            if st in state["eval_steps"]:
                continue
            res = read_json(ev / f"step{st}" / "results.json")
            full = step0_full and total is not None and st == total
            if res is None or not complete(res, full):
                break
            send_eval(st, res)
        state_p.write_text(json.dumps(state))

        done = (run_dir / "DONE").exists() or (run_dir / "FAILED").exists()
        ckpts = sorted(int(p.stem[4:]) for p in (run_dir / "ckpt").glob("step*.tar") if p.stem[4:].isdigit())
        all_evaluated = all(s in state["eval_steps"] for s in ckpts)
        if not a.follow or (done and all_evaluated):
            break
        if time.time() - t0 > a.max_wait_h * 3600:
            print("max wait reached; finishing with what is there", flush=True)
            break
        time.sleep(a.poll)

    # summary = last evaluated checkpoint; status
    last = max([s for s in state["eval_steps"] if s > 0], default=None)
    status = next((m for m in ("DONE", "FAILED", "CANCELLED") if (run_dir / m).exists()), "incomplete")
    wb.summary["status"] = status
    if last is not None:
        res = read_json(run_dir / "evals" / f"step{last}" / "results.json") or {}
        wb.summary["last_eval_step"] = last
        for k, v in flatten(res).items():
            wb.summary[f"final/{k}"] = v
    art = wandb.Artifact(f"{run_id}-results", type="eval-results",
                         description=f"results.json per checkpoint, run_info.json and train.log of {run_dir}")
    for p in sorted((run_dir / "evals").glob("step*/results.json")) if (run_dir / "evals").exists() else []:
        art.add_file(str(p), name=f"evals/{p.parent.name}/results.json")
    if Path(a.step0).exists():
        art.add_file(a.step0, name="step0/results.json")
    for fn in ("run_info.json", "train.log"):
        if (run_dir / fn).exists():
            art.add_file(str(run_dir / fn), name=fn)
    wb.log_artifact(art)
    wb.finish()
    print(f"finished: {status}, metrics lines {state['metrics_lines']}, eval steps {sorted(state['eval_steps'])}", flush=True)


if __name__ == "__main__":
    main()
