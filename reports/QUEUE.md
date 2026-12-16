# Work queue

Maintained by the planner (and the author). The worker does the items in order and marks each one done here, with
the commit. Last updated by the planner: 2026-12-16 (after stage 1).

**Hardware note:** whatever GPU you have, follow the CLAUDE.md hardware check. Stages 1 and 1b need the GPU only
for evaluation (no training).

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
