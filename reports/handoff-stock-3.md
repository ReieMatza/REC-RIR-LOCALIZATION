# Stock-take by worker 3 (handoff task 0)

Written 2026-12-11 ~20:10Z on host `reie-ssh4-0-31` (2× RTX A5000, 24 GB each), branch `twin-adapt` at `91fc156`.

## Processes, GPUs, locks

- Both GPUs idle (3 MiB used, no processes) before anything was started. No python, queue or watcher process of the
  previous worker is alive (the PIDs in `experiments/twin-adapt/phase3_r6.pid` (433013) and in
  `experiments/data-limit/final_chain.sh` (430820, 430821) are gone).
- `experiments/distill/.status.lock` and `.git.lock` are empty files used with `flock`; nothing holds them.
- `experiments/data-limit/lc/*` and `spk/*`: every run has `DONE` and its step-2 500 evaluation; the `.claim` files
  belong to finished runs and block nothing.
- Old `CLAIM` / `chain.lock` files in `a6-*` and `epoch35-zfree-w09-mix-dechorate-2gpu` are from the November A6
  queue on other hosts; their runs are finished, they are left untouched.
- `/dev/shm` is 64 MB: evaluation loaders must keep few workers (as the scripts already do: `--workers 2`,
  `--eval-workers 2`).

## Half-done work of the previous worker

1. **R6 (twin-adapt phase 3) folds 2–6 did NOT finish.** The `STATUS.md` line of 2026-12-11T03:49Z ("folds 2-6
   finished") is wrong. What happened (from `phase3-source-holdout-g{0,1}/run.log`):
   - 03:21Z / 03:49Z: the first resume crashed at once in `wandb.init` (`WANDB_API_KEY invalid`: the script passed
     the first line of `/storage/reie/.WANDB_KEY`, which reads `WANDB_API_KEY=<key>`, as the key). The wrapper then
     wrote the "finished" STATUS line regardless of the exit status.
   - 04:59Z: relaunched with the key parsed correctly (the uncommitted edit to `scripts/twin_adapt/run_phase3_r6.sh`,
     now committed). Folds 0 and 1 were skipped (results exist), folds 2 (GPU 0) and 3 (GPU 1) trained to epoch 3
     of 8; the logs stop at 06:02Z / 05:58Z with no exit line: the processes died with the previous worker's host.
   - On disk: `fold_00_S0` and `fold_01_S1` complete (summary, preds, last.pt, from 2026-12-02); `fold_02_S2` and
     `fold_03_S3` empty (no checkpoint; `--resume` will restart them from epoch 0); folds 4, 5, 6 not started.
   - Consequence: handoff task 2 (R6 report) is blocked until folds 2–6 are run (8 epochs each, about 20 min per
     epoch on the previous GPUs). Per the handoff rules I skip ahead and run them after task 4, then write R6.md.
2. **W&B.** The host is logged in through the key file; scripts that read the key with `head -n1` (the R6 wrapper
   before the fix, `experiments/data-limit/final_chain.sh`) failed. `cv_queue.env_for` (used by `dl_run.py`)
   parses it correctly. The data-limit report's W&B summary table was not logged (final_chain.log: "W&B logging
   failed"); the run-level W&B syncs of the data-limit runs did work.
3. **Uncommitted files in the checkout** (left by earlier workers): `config/reie_*_local*.txt` (local speech/noise
   lists used by the R6 wrapper), `config/twin-adapt/{phase4,pilot}-train-rir-*.txt`,
   `scripts/gen_dechorate_wall_pattern_twin.py`, `scripts/viz/`. Not part of this queue; left as they are, except
   the three `config/reie_*_local*.txt` lists, committed because the R6 wrapper needs them.

## Storage

`/storage/reie` mounted (Lustre, 1.4 TB free). Readable: the checkout, the locked checkpoint
`experiments/free-mic-z-h100-miczfree-s2033/ckpt/best.tar`, `data/twin-adapt-pairs/dechorate-arr01/twin`,
`experiments/{distill-cv,data-limit,twin-adapt}`, `reports/distill-cv/folds.json`, `reports/data-limit/subsets.json`.
