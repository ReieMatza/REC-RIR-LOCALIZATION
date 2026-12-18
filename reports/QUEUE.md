# Work queue

Maintained by the planner (and the author). The worker does the items in order and marks each one done here, with
the commit. Last updated by the planner: 2026-12-17 evening (E1 restart after a crash).

**Hardware note (2026-12-17, 22:40 Israel time):** the previous worker crashed during E1 (item 7). The new host has
**2× RTX 6000 Ada**.
- Run **two E1 runs in parallel, one per GPU**. Each run is a single-GPU job with micro-batch 2 × 2-step
  accumulation = effective batch 4, exactly as the runs already started, so all 12 runs stay comparable. No
  multi-GPU (DDP) runs.
- Do the CLAUDE.md smoke test once on the new GPUs (one run's setting, 50 steps).
- Two runs report in parallel, so always `git pull --rebase` before every push (also in the automatic per-run
  pushes of `scripts/id_distill/`).

Earlier items (six-fold learning curve, R6) are done: see the 2026-12-13T19:32Z SUMMARY in
`reports/twin-adapt/STATUS.md`.

## 1. In-distribution distillation, stage 1: filter, twin check, zero-shot, data report — DONE (2026-12-16, commit 991ed6c)

Plan: `reports/id-distill/EXPERIMENTS_ID_DISTILL.md`, **stage 1 only** (sections 1.1–1.5):
- the corpus envelope;
- rules R1–R13 on every dEchorate RIR (all 6 arrays, all sources) and every BUT RIR;
- the twin check;
- the zero-shot evaluation of the locked model on the ID twins and the ID measured RIRs;
- `reports/id-distill/stage1.md`.

**No training.** Do not start stage 2.

## 2. Stop (stop point 1) — DONE (2026-12-16; summary at the top of STATUS)

Write a short summary at the top of STATUS (ID counts per dataset, distinct ID source and microphone positions
per room, the locked model's zero-shot numbers on the ID twins and measured RIRs, the twin-check differences),
push, and stop. The planner and the author review `stage1.md` and release stage 2 here.

## Decisions on stage1.md section 5 (planner and author, 2026-12-16)

The plan now has an "Amendments 2026-12-16" section. In short:
1. **E1 data are not new (point 1):** E1 stays, but only behind a numeric teacher gate. It then tests exactly the
   author's hypothesis: same pairs, a teacher that works on their twins.
2. **Fidelity (point 2):** a unit counts only if the teacher-on-twin within-microphone r is ≥ 0.5; at least 6
   counted units.
3. **RT60 is at most part of the problem (point 3):** your check is now stage 1b, extended with the synthetic error
   by angle. The twin failures are at near-endfire positions (A0 × S8 3.5°, A1 × S8 177.2°, A0 × S1 13.9°), so we
   test whether the model is weak at endfire on its own synthetic data.
4. **Gate (c) (point 4):** for each of A0 and A1, new teacher on the dEchorate ID twins ≤ 25° raw and
   within-microphone r ≥ 0.6. If it fails, no E1 or E2.
5. **The 23 pairs of T6 (point 6):** dropped from training, kept in the test sets.
6. **E2 (point 7):** exploratory, folds C236 and L212 only, no dEchorate fold, no verdict.

## 3. In-distribution distillation, stage 1b: synthetic error by angle, re-simulated twins — DONE (2026-12-16, commit b06dad2)

Plan: `reports/id-distill/EXPERIMENTS_ID_DISTILL.md`, **stage 1b only** (1b.1–1b.3):
- the locked model's synthetic test error per angle bin, source–line offset and elevation;
- the dEchorate ID twins re-simulated with room height 2.5 m (H), RT60 ≥ 0.2 s (T) and both (HT), same positions
  and absorption draws;
- the locked model on all of them;
- `reports/id-distill/stage1b.md` with the reading of 1b.3 at the top.

**No training.** Do not start stage 2.

## 4. Stop (stop point 1b) — DONE (2026-12-16; summary at the top of STATUS)

Write a short summary at the top of STATUS (the 1b.3 reading, synthetic error and flip rate near 0° and 180°
against overall, twin raw error per array for original / H / T / HT, S8 and A0 × S1 per variant), push, and stop.
The planner and the author review `stage1b.md` and decide on stage 2 here.

## Decisions on stage1b.md section 3 (planner and author, 2026-12-16 evening)

The plan now has an "Amendments B" section. In short:
1. **Stage 2 is not run.** We agree with you: the range change alone can't reach gate (c). Instead, **metadata
   is clamped into the corpus range** (room height ≥ 2.5 m, RT60 ≥ 0.2 s) for teacher and student alike. The
   teacher (the locked model) hears the HT twins you already simulated; the student hears the measured RIRs.
2. **Gate (c) is replaced by a data gate:** after the filters, each E1 fold keeps at least 3 training sources per
   array with at least 10 pairs each.
3. **Your shift test is stage 1c**, with fixed readings, together with a clamped-metadata zero-shot on the measured
   RIRs.
4. **E1 uses the six cross-validation folds**, with a fixed criterion for the teacher-noise hypothesis (mean r at
   least 0.15 above the cross-validation, without fewer correct units).
5. **E2 waits** until after the E1 review.

## 5. Stage 1c: position-shift test and clamped zero-shot (evaluation only) — DONE (2026-12-17, commit cc666db)

Plan: stage 1c (1c.1, 1c.2) → `reports/id-distill/stage1c.md`. No training. Then continue.

## 6. Stage 3: HT pair files, training filters, data gate, σ — DONE (2026-12-17, commit cc666db; data gate passed)

Plan: stage 3 → `reports/id-distill/stage3.md`. If the data gate fails: BLOCKED line with the counts, then go to
item 8.

## 7. E1: new sources in known rooms, arms D and L, 6 folds (12 runs) — DONE (2026-12-18, commit 0128a63; restarted 2026-12-17 on 2x RTX 6000 Ada)

**State on 2026-12-17 22:40 (Israel time):**
- Started 18:16Z on one GPU, in the order f1-D, f1-L, f2-D, …; no E1 result reached the branch before the crash.
- Check the E1 run folders under `/storage/reie/experiments/id-distill/`:
  - a run is finished only if its step-5000 evaluation exists; keep it and report it;
  - move every other started run to `_interrupted/` and rerun it from the start.
- Make sure the watchdog (`scripts/id_distill/e1_watchdog.py`) runs again, for both GPUs.

Plan: stage 4 (E1) with amendments B1 and B4, evaluation and verdicts as written (including the hypothesis
criterion) → `reports/id-distill/e1_interim.md` after every fold, then `reports/id-distill/e1.md` with the
verdict lines at the top. W&B group `id-distill`.

## 8. Stop (stop point E1) — DONE (2026-12-18; summary at the top of STATUS)

Write a short summary at the top of STATUS:
- the stage 1c readings per failing cell;
- the clamped zero-shot against stage 1;
- the stage 3 counts and gate;
- the E1 verdicts (framework works; hypothesis supported; D against L), with mean r and units correct per arm next
  to the cross-validation.

Push and stop. E2 waits for the review.
