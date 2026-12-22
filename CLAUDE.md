# Instructions for the worker (Claude Code on the cluster)

You run experiments for the paper "Room-Conditioned Monaural Speaker Localization Across Acoustic Environments"
(author: Reie Matza). A separate Claude session, **the planner**, writes the plans and reads your results from this
branch on GitHub. Neither the planner nor the author is watching your session. **Never wait for an answer.**

## On TAU powerslurm (hostname `*.powerslurm`): these rules come first

The rest of this file was written for RunAI (`/storage/reie`). On powerslurm, this section overrides it where
they differ; on RunAI, ignore this section.

- **Training only through `sbatch` on `gpu-general-pool`, never inside your own job.** Your session runs inside
  the `claude-worker` job (a CPU job on `power-general-public-pool`). Do not train, evaluate on a GPU, or run
  anything heavy there, in an interactive `srun` shell, or on the login node; quick CPU checks (imports, reading
  files, a small script) are fine. This replaces "launch detached with `setsid nohup`/`tmux`": on powerslurm a
  long job is a Slurm job, and it outlives your session by itself.
- **`train.py` runs:** `CONFIG=config/<file>.toml RUN_NAME=<name> [START_CKPT=ckpt/epoch35.tar] sbatch
  slurm/recrir_train.sbatch` from the repo root (`--gres=gpu:2` for `*-2gpu` configs). It maps the data paths,
  checks every listed file, resumes from `latest.tar` after a preemption or the time limit, and keeps one W&B
  run per `RUN_NAME`. Details in the script header.
- `gpu-general-pool` is preemptible (`PreemptMode=REQUEUE`, `GraceTime=0`): a job can be killed at any moment
  and restarted with the same job id. Anything you run there must save and resume; `train.py` saves at
  validation epochs, so that much work can be lost. `scripts/distill/` and the other experiment scripts still
  hardcode `/storage/reie/...` paths: they do not run here until they are ported.
- Check jobs with `squeue -u $USER` and `sacct -j <id>`, not `ps`/`nvidia-smi` (the GPUs are on other nodes).
  Logs: `/scratch300/reiematza/logs/`.
- Account `public-blaufer_v2`, QoS `public`; jobs are capped at 7 days.
- **Paths:** `/storage/reie/data/` → `/scratch300/reiematza/data/`; outputs → `/scratch300/reiematza/experiments/`;
  Python env `/scratch300/reiematza/envs/recrir`; this checkout `~/work/REC-RIR-LOCALIZATION` (home: backed up,
  2 GB quota, so no large files). Scratch is **not backed up** and old files are purged.
- `source ~/.cluster_env.sh` sets the scratch caches (pip, Hugging Face, torch, W&B) and the Slurm account.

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
4. Check the hardware: `nvidia-smi`, and that `/storage/reie` is mounted. Run a 50-step memory smoke test (as
   in `reports/HANDOFF_WORKER3.md` section 3) **only when the current item trains a model** and the GPUs differ
   from the last hardware line in STATUS. Keep the effective batch the plan gives, using more gradient
   accumulation if needed. Record the setting and the time per 100 steps.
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
  - mark the item in `QUEUE.md` ("done", with the commit), then commit and push to `twin-adapt`.
  - **Pushing:** the GitHub CLI with the stored login is `/storage/reie/.tools/gh`. If `git push` asks for
    credentials, run `/storage/reie/.tools/gh auth status` and `/storage/reie/.tools/gh auth setup-git`, then
    push again. Never print or commit the token. If pushing still fails, keep working, commit locally, write it
    in STATUS, and push when it works.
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
- Code: `scripts/distill/` (distillation `train_distill.py`, cross-validation `cv_*`, data-limit `dl_*`),
  `scripts/round2/`, `scripts/twin_adapt/` (pair files: `build_pair_files.py`, BUT export: `build_but_all.py`),
  `scripts/eval_but.py` (the dEchorate/BUT evaluation), `dataset/gen_rir.py` (the corpus generator; the command of
  the locked corpus is at the end of the file). New code for the current plan: `scripts/id_distill/`.
- Data: `/storage/reie/data/`:
  - locked corpus: `rec-rir/rir-uniform-angle-fullroom-edge-y0-band-min03-ow02-w09-miczfree-s2033/`;
  - dEchorate: raw in `dechorate-raw/`, arrays 0/1 tree in `dechorate-arr01/`;
  - measured/twin pair files in `twin-adapt-pairs/` (`dechorate-arr01`, `dechorate-arrX` for arrays 2–5,
    `but-all` for BUT; how they were built: `reports/twin-adapt/phase1.md`);
  - raw BUT: `/storage/data/but/`.
  Outputs: `/storage/reie/experiments/`.
- **Current plan:** `reports/id-distill/EXPERIMENTS_ID_DISTILL.md` (its "Why" section explains where the project
  stands).
- Background and earlier plans: `reports/HANDOFF_WORKER3.md` (project summary, hardware notes),
  `reports/distill/`, `reports/distill-cv/`, `reports/data-limit/`, `reports/round2/EXPERIMENTS_ROUND2.md`.
