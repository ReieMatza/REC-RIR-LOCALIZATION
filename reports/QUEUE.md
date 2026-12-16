# Work queue

Maintained by the planner (and the author). The worker does the items in order and marks each one done here, with
the commit. Last updated by the planner: 2026-12-16.

**Hardware note:** whatever GPU you have, follow the CLAUDE.md hardware check. Stage 1 needs the GPU only for
evaluation (no training).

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
