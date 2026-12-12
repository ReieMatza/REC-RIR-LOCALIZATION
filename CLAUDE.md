# Instructions for the worker (Claude Code on the cluster)

You run experiments for the paper "Room-Conditioned Monaural Speaker Localization Across Acoustic Environments"
(author: Reie Matza). A separate Claude session, **the planner**, writes the plans and reads your results from this
branch on GitHub. Neither the planner nor the author is watching your session. **Never wait for an answer.**

## At the start of every session (also after a crash or a restart)

1. `cd /storage/reie/REC-RIR-LOCALIZATION && git fetch origin && git checkout twin-adapt && git pull`.
2. Read, in this order:
   - `reports/QUEUE.md`: what to do, in order, with the state of each item;
   - the top 20 lines of `reports/twin-adapt/STATUS.md`: what happened last (newest line first);
   - the plan files that `QUEUE.md` names for the current item.
3. **Find out what is really running and what is half-done. Don't trust a STATUS line without checking**; one
   earlier line said R6 had finished when it had not.
   - `nvidia-smi`, and `ps -ef | grep -E "train_distill|eval|watchdog|run_"`;
   - the run folders of the current item under `/storage/reie/experiments/`: a run is finished only if its
     final evaluation file exists.
   - Do **not** start a second copy of a job that is still running.
   - Move the folder of an interrupted run to `_interrupted/` next to it, then rerun it from the start.
4. Check the hardware: `nvidia-smi`, and that `/storage/reie` is mounted. If the GPUs differ from the last
   hardware line in STATUS, run a 50-step memory smoke test as in `reports/HANDOFF_WORKER3.md` section 3. Keep
   the effective batch at 4, using more gradient accumulation if needed. Record the setting and the time per 100
   steps.
5. Write a STATUS line: "Worker took over: <host, GPUs>; <what is running, done, half-done>; resuming <item>".
   Push it.
6. Continue `QUEUE.md` from the first unfinished item.

## While working

- **Long jobs must survive your session.** Launch them detached (`setsid nohup … > log 2>&1 < /dev/null &`, or
  `tmux`), with logs under `/storage/reie/experiments/`. Keep the watchdog running
  (`scripts/worker3_watchdog.py`): it writes WATCHDOG lines into STATUS.
- **After every finished run or step:**
  - add one STATUS line (newest first) with the key numbers;
  - update the item's report or interim file under `reports/`;
  - mark the item in `QUEUE.md` ("done", with the commit), then commit and push to `twin-adapt` with
    `/storage/reie/.tools/gh` as before.
  - Small text and image files only: no checkpoints, audio or large CSVs.
- **W&B:** log to project `rec-rir-localization`, in the group named in the plan. Use the key stored on the host;
  never print or commit it. If W&B fails, keep training, log locally, note it in STATUS, and back-fill with
  `scripts/distill/wandb_sync.py`.
- **Blockers:** if something blocks, write a `BLOCKED` line in STATUS with the reason, skip to the next item,
  and return to it at the end.

## Rules

1. Never modify the locked model
   (`/storage/reie/experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar`, config
   `config/Rec-RIR-heads-only-free-mic-z-h100-miczfree-s2033-2gpu.toml`) or any data tree in place.
2. No invented or carried-over numbers. Every number states checkpoint, split, clips or RIRs, SNR and seed.
3. Readings and verdicts fixed in a plan are applied as written, never changed after seeing results.
4. **No training that `QUEUE.md` does not list.** New work comes only through `QUEUE.md`, written by the
   planner or the author.
5. Do not change the paper.
6. When `QUEUE.md` is finished: write a short summary at the top of STATUS, push, and stop.

## Where things are

- Python: `/storage/reie/.venv_custom_ssh/bin/python`, run from the repo root.
- Code: `scripts/distill/` (distillation, cross-validation `cv_*`, data-limit `dl_*`), `scripts/round2/`,
  `scripts/twin_adapt/`.
- Data: `/storage/reie/data/` (pairs in `twin-adapt-pairs/`). Outputs: `/storage/reie/experiments/`.
- Background and earlier plans: `reports/HANDOFF_WORKER3.md` (project summary, hardware notes),
  `reports/data-limit/`, `reports/distill-cv/`, `reports/round2/EXPERIMENTS_ROUND2.md`.
