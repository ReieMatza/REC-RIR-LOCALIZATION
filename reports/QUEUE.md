# Work queue

Maintained by the planner (and the author). The worker does the items in order and marks each one done here, with
the commit. Last updated by the planner: 2027-01-01 10:10 Israel time (SoundSpaces fine-tune: items 33-35; this trains models).

**Hardware note:** from 2026-12-24 a new worker with **one GPU**. Training runs one at a time, micro-batch 2 ×
2-step accumulation = effective batch 4, as in E1 (raise the accumulation only if memory requires it, keeping
effective batch 4). No multi-GPU (DDP) runs. `git pull --rebase` before every push. The GPU is new, so do the
CLAUDE.md hardware check and the 50-step smoke test.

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

## Decisions on E1 (planner and author, 2026-12-18)

The plan now has an "Amendments C" section. E1's verdicts stand as written:
- hypothesis not supported;
- D and L partial;
- D against L "neither better".

Two observations need more runs before they can be claimed: L reverses held-out pairs more often than D, and single
runs are noisy. So E1 is repeated with two more training seeds, with two claims fixed in advance and judged on the
new seeds only. Then E2 runs, as an exploratory test.

## 9. Stage 4b: E1 seed replicates (24 runs) — DONE (2026-12-19, commit 2424469)

Plan: stage 4b of `reports/id-distill/EXPERIMENTS_ID_DISTILL.md`.
- Seeds 2025, then 2026; arms D and L; six folds; everything else as in E1.
- `e1_seeds_interim.md` after every run, then `reports/id-distill/e1_seeds.md` with claim 1 (D better than L) and
  claim 2 (D reverses less) at the top, judged on the new seeds only.
- Put the claim rules in code and push them before the first result, as in E1.

## 10. Stage 5: E2, new rooms (exploratory, 4 runs) — DONE (2026-12-19, commit a8bb164)

Plan: stage 5, with the batch balance of amendment C3.
- Folds C236 and L212, arms D and L, seed 2024.
- Training filter and BUT pair files as described there.
- Result: `reports/id-distill/e2.md`, descriptive, no verdict, with the held-out room's zero-shot next to the arms.

## 11. Summary of stage 4b and E2 (do NOT stop here) — DONE (2026-12-19; summary in STATUS)

Write a short summary at the top of STATUS:
- claims 1 and 2;
- per-seed mean r and units correct for D and L (seeds 2024, 2025, 2026);
- reversals per arm and seed;
- the median per-unit range of r (run-to-run noise);
- E2 per fold and arm: ordered correctly, r, raw against the constant and against zero-shot.

Push, and **continue with item 12** (added 2026-12-18 so the GPUs don't idle).

## 12. Stage 6: D-clean (18 runs) — DONE (2026-12-20, commit 9e7232e)

Plan: stage 6 of `reports/id-distill/EXPERIMENTS_ID_DISTILL.md` (amendments D).
- Train only up to the trunk, with only the trunk loss (λ fixed from the E1 logs).
- Seeds 2024, 2025, 2026 × six folds; otherwise as E1.
- First `dclean_preflight.md` (λ, smoke test, gradient check) and the claim rules in code, pushed before any
  result.
- `dclean_interim.md` after every run, then `reports/id-distill/dclean.md` with claims C1–C3 at the top.
- If the free GPU would otherwise idle while E2 finishes, it may start the D-clean pre-flight and runs, once the
  pre-flight and the rules are pushed.

## 13. Stop (stop point D-clean) — DONE (2026-12-20; summary at the top of STATUS)

Write a short summary at the top of STATUS:
- claims C1–C3;
- λ;
- per-seed mean r, units correct and reversals for D-clean and D;
- the held-out cleaning gap (L_trunk, L_emb, L_KL) for zero-shot, D and D-clean.

Push and stop.

## Decisions after D-clean (planner and author, 2026-12-20)

D-clean is done. The author released one more experiment: **D-diff** (plan "Amendments E", stage 8). It is D plus a
loss that matches the student's embedding *difference* between two sources at the same microphone to the
teacher's difference on their twins.

## 14. Stage 8: D-diff (pre-flight + 18 runs) — DONE (2026-12-21, commit 0081544)

Plan: stage 8 of `reports/id-distill/EXPERIMENTS_ID_DISTILL.md`.
1. Build the pairs-of-pairs sampler, the shared speech/noise/gain, L_diff, σ_Δ (`sigma_diff_HT.pt`) and the
   alternating real/synthetic micro-batches.
2. Run the 500-step pre-flight with λ = 0 and fix λ. Write `ddiff_preflight.md`, put the claim rules E-A to E-D in
   code, and push both **before the first D-diff run**.
3. Run six folds × seeds 2024, 2025, 2026, two single-GPU runs in parallel. Update `ddiff_interim.md` after every
   run, then write `reports/id-distill/ddiff.md` with the claims at the top.

## 15. Stop (stop point D-diff) — DONE (2026-12-21; summary at the top of STATUS)

Write a short summary at the top of STATUS and push:
- claims E-A to E-D;
- λ;
- per seed: mean r, units correct, reversals and raw angle for D-diff and D;
- the held-out cleaning gap (L_trunk, L_emb, L_KL) and the difference gap for zero-shot, D and D-diff.

Then stop.

## Decisions after D-diff (planner and author, 2026-12-21)

D-diff is closed: E-A, E-B and E-C not shown, E-D "not worse". No more loss variants of D, and D-full is not run.
The author released one baseline: **L-full**, arm L with the whole model trainable, heads included (plan
"Amendments F", stage 9).

## 16. Stage 9: L-full (18 runs) — RESUMED (QUEUE 19)

**PAUSE (planner, 2026-12-21 10:15 Israel time):** let the L-full runs that are in progress finish their step-5000
evaluation and report them as usual, but **start no new L-full run**. Then go to item 18 (embedding headroom test).
L-full resumes in item 19.

Plan: stage 9 of `reports/id-distill/EXPERIMENTS_ID_DISTILL.md`.
1. Add the L-full arm (all parameters trainable; BatchNorm statistics frozen, as in L). Report the trainable
   parameter count next to L's. Put the claim rules F-A to F-D in code and push them before the first result.
2. Run six folds × seeds 2024, 2025, 2026, two single-GPU runs in parallel. Update `lfull_interim.md` after every
   run, then write `reports/id-distill/lfull.md` with the claims at the top.

## 17. (moved) The L-full stop is now item 20

Write a short summary at the top of STATUS and push:
- claims F-A to F-D;
- per seed: mean r, units correct, reversals, raw angle and memorisation for L-full, L and D;
- the guard range of the L-full runs.

Then stop.

## Decisions on the embedding stage (planner and author, 2026-12-21)

The author asked whether the embedding stage (everything after Rec-RIR's pooling over time) is the weak link. Its
convolutions see only about 7 frequency bins, and its max pool drops frequency position. The author asked to test
this **before** L-full.

## 18. Embedding headroom test (cache + 6 heads + 2 confirmation runs) — DONE (2026-12-21/22; summary in STATUS)

Plan: `reports/embedding/EXPERIMENTS_EMBEDDING_HEADROOM.md`.
- H0: the feature cache and its check. If the check fails: BLOCKED, then go to item 19.
- H1, in the plan's order: 4a, 4b, 4c, then 3, 2, 1, then the confirmation runs (4\* and 3, seed 2025).
- `H1_interim.md` after every head, then `reports/embedding/headroom.md` with the reading at the top.
- Write a short summary at the top of STATUS (the reading, Δ per seed, every head's test angle and distance, the
  dEchorate twin-to-measured gaps), push, and **continue with item 19** (do not stop).

## 19. Resume L-full — PAUSED (2026-12-21 17:27Z)

Continue item 16 from the first L-full run that has no step-5000 evaluation. Same rules as item 16.

**PAUSE (planner, 2026-12-21 17:30Z):** let the L-full runs in progress finish their step-5000 evaluation and report
them as usual, but **start no new L-full run**. Then go to item 21. L-full resumes in item 22.

## 20. (moved) The L-full stop is now item 23

## Decision on the embedding stage (planner and author, 2026-12-21 evening)

Headroom reading MODEST (4c +1.4° over today's design on synthetic, no change on measured). 4c is **not**
integrated into the full model for now. The author asks whether a new embedding stage distils better: tested in
item 21 **before** the rest of L-full.

## 21. Distillation with the headroom composites (G0 + 36 runs) — DONE, stopped after seed 2024 (2026-12-22; reports/embedding/distill.md)

Plan: `reports/embedding/EXPERIMENTS_EMBEDDING_DISTILL.md`.
- G0: build the composites C-4c and C-3, run the reproduction check, σ for L_emb, and the smoke test. If the check
  fails: BLOCKED, then item 22.
- G1: 2 composites × 6 folds × seeds 2024, 2025, 2026, in the plan's order; `G1_interim.md` after every pair.
- Then `reports/embedding/distill.md` with G-A and G-B at the top. Write a short summary at the top of STATUS, push,
  and **continue with item 22** (do not stop).

**STOP (planner and author, 2026-12-22 13:50Z):** item 21 stops after seed 2024. Let the seed-2025 runs
already training finish their step-5000 evaluation and report them in `G1_interim.md` as extra information, but start
**no new item-21 run**. Write `reports/embedding/distill.md`: G-A **"not shown, stopped after seed 2024"** (seed 2024,
12 units: mean r C-4c −0.23, C-3 +0.02, E1 D +0.45; units correct 4/12, 5/12, 9/12; reversals 6, 3, 1). G-B guard as
it stands. Add the extra seed-2025 runs as descriptive. Then go to item 22 (resume L-full).

## 21b. Head sharpness and sensitivity checks (evaluation only; runs alongside item 21) — DONE (2026-12-22)

Plan: `reports/embedding/EXPERIMENTS_HEAD_SENSITIVITY.md`. No training.
- Start it now, alongside item 21. Do not stop or delay item 21's runs. The checks are small and can share a GPU.
  If GPU memory is too tight, run them between two pairs of item 21.
- It needs the step-5000 checkpoints of item 21 C-3 and C-4c, folds 1-4, seed 2024. These already exist.
- Write `reports/embedding/sensitivity.md` with the readings at the top, add a STATUS line, mark this item done and
  push. Then continue with item 21 as before.

## 22. Resume L-full — PAUSED (2026-12-24, worker change); resumes in item 25b

The previous worker stopped. Its last push was 2026-12-22 18:23Z, after L-full f3 and f4 of seed 2025. **Do not run
L-full now.** First do the takeover check below, then items 24b and 25. L-full resumes in item 25b.

## 23. (moved) The stop is now item 26

## Decision (planner and author, 2026-12-22 afternoon)

The embedding track is closed: item 21 was stopped, and 21b showed that heads refitted on frozen features are
brittle, and attention more so. The robust-convolution heads are parked. The next question is whether the number of
measured positions is the limit. Plan: `reports/positions/EXPERIMENTS_POSITIONS.md`.

## 24. P0: extra measured data with known geometry (CPU, no training; start now, alongside item 22) — DONE (2026-12-22; D0 PASS)

Plan `reports/positions/EXPERIMENTS_POSITIONS.md`, stage P0. It runs in parallel with L-full and must not slow it
down. Twin simulation may share a GPU briefly. Write `reports/positions/P0_data.md` with gate D0 at the top, then a
STATUS line, and push. If a dataset cannot be downloaded or has no usable geometry: note it, skip it and continue.

## Takeover 2026-12-24 (new worker, one GPU): read before item 24b — DONE (2026-12-24; STATUS)

The previous worker stopped without reporting after 2026-12-22 18:23Z. Its detached jobs may have kept running for a
while, and `scripts/positions/run_k.sh` was set to start K by itself after the L-full chain. Before running anything:
1. **Jobs on another host.** `/storage` is shared, but `nvidia-smi` and `ps` only show this host. For every run folder
   under `/storage/reie/experiments/id-distill/` (L-full) and the positions/K folders, check the newest log time.
   If a log changed in the **last 30 minutes**, that job may still be running elsewhere: do not touch it. Write a
   STATUS line and check again later.
2. **Unreported finished runs.** Every L-full or K run with a final step-5000 evaluation that has no STATUS line yet:
   report it now (STATUS line, interim files), in the item's usual format. Do not rerun it.
   - **Exception:** K-more runs (group G2 = dEchorate A2–A5) trained with the stored twins are invalid under the
     amendment below. Move their folders to `_invalid_stored_twins/` and report them in one line as "invalid,
     rerun". K-fewer runs use only A0/A1 pairs and stay valid.
3. Half-done runs: as CLAUDE.md (move to `_interrupted/`, rerun from the start when their item comes).
4. Write the takeover STATUS line and push.

## 24b. HT twins for dEchorate arrays 2–5 (amendment 2026-12-24; before any K-more run) — DONE (2026-12-24; check PASS, reports/positions/K_G2_HT.md)

Plan `reports/positions/EXPERIMENTS_POSITIONS.md`, amendment 2026-12-24.
- Re-simulate the twin of each of the **1 455** A2–A5 pairs that pass the 2 ms rule, with the procedure of stage
  1b.2 of `reports/id-distill/EXPERIMENTS_ID_DISTILL.md`: the same generator and positions, with room height and RT60
  **clamped exactly as in the metadata** (height 2.5 m, RT60 ≥ 0.2 s).
- Write to a new tree (`dechorate-arrX-twin/HT`) and rebuild the G2 pair file on it. Keep the same 1 455 pairs: do
  not re-apply the 2 ms rule.
- Check: 100 pairs, the room parameters of the twin equal the clamped metadata (max |diff| 0). Write
  `reports/positions/K_G2_HT.md`, STATUS line, push.

## 25. K: the learning curve (GPU, before the rest of L-full) — DONE (2026-12-25; reports/positions/K.md). K-more seed 2025 skipped by the author

Same plan, stage K: K-more seed 2024 (with the HT twins of item 24b), then K-fewer k = 3 and k = 4, then K-more seed
2025 (24 runs at most; skip any run already valid and reported). On one GPU this takes about 1.5 days. **Stop
`run_k.sh` from starting L-full, or K, by itself:** run the items in this order.
Record `K_subsets.json` before any run. Then write `reports/positions/K.md` with K-A, K-B and the guard at the top.

## 25a. TG: training-pair gap check (evaluation only; alongside item 25) — DONE (2026-12-25, FLOOR, reports/positions/TG.md; K-more G2 added 2026-12-27)

Plan `reports/positions/EXPERIMENTS_POSITIONS.md`, amendment 2026-12-25, section TG. No training.
- Run it now, between K runs or sharing the GPU, without delaying K by more than about an hour.
- Include every k = 3 fold that is finished by then.
- Write `reports/positions/TG.md` with the reading at the top, add a STATUS line and push.

## 25c. L-more (after item 25, before item 25b) — DONE (2026-12-26, commit c621584; L-A NOT SHOWN, reports/positions/Lmore.md)

**Author, 2026-12-25:** skip the remaining K runs and start L-more now, so that L-full has more time before RunAI closes on Thursday 2026-12-31.

Same plan, amendment 2026-12-25, section L-more: 6 folds × seeds 2024 and 2025 = 12 runs, one at a time.
`reports/positions/Lmore_interim.md` after every run. Then `reports/positions/Lmore.md` with L-A and the guard at the
top. STATUS summary, push, then item 25b.

**Order from here: 25 (with 25a alongside) → 25c → 25b → 26.**

## 25b. Resume L-full (after item 25c) — DONE (2026-12-27; F-A and F-B NEITHER BETTER, F-C L-FULL REVERSES MORE, reports/id-distill/lfull.md)

Continue item 16 from the first L-full run that has no step-5000 evaluation (8 runs left: seed 2025 folds 1, 2, 5, 6
and seed 2026, unless the takeover check finds more finished). About 2.5 h per run on one GPU. Same rules as item 16.

## 26. Stop — DONE (2026-12-27; summary at the top of STATUS)

Write a short summary at the top of STATUS and push:
- claims F-A to F-D;
- per seed: mean r, units correct, reversals, raw angle and memorisation for L-full, L and D;
- the guard range of the L-full runs.

Also repeat the summary of item 21 (G-A, G-B) in one line. Also add one line each for items 24 (D0, new kept geometries), 25 (K-A, K-B, next step from the plan's table), 25a (TG reading, R) and 25c (L-A). Then stop.

**After item 25, push the K summary at the top of STATUS before starting 25b.** The planner reads it then.

## Decision (planner and author, 2026-12-28)

The positions track is closed: K-A unclear, K-B and L-A not shown, and TG reads FLOOR. **No D-big run** on the P0 data.
The next question is whether a simulator with scattering and diffraction (SoundSpaces 2.0) reproduces the measured
failure. Plan: `reports/soundspaces/EXPERIMENTS_SOUNDSPACES.md`. **No training in items 27–29.**

## 27. SS1: SoundSpaces feasibility (CPU, no model) — DONE (2026-12-28; control PASS after a speed-of-sound correction, FAIL as delivered; reports/soundspaces/SS1.md)

Plan section SS1:
- install in a separate environment;
- build the dEchorate shoebox at the HT height with the HT twin absorption;
- run the control against 50 HT twins (BLOCKED and stop if the arrivals disagree);
- check whether direct-path-only rendering is possible;
- measure the speed.

Then `reports/soundspaces/SS1.md`, a STATUS line and push.

## 28. SS2: reproduction test (evaluation only) — DONE (2026-12-28; PARTIAL but CONTROL OFF, confounded; reports/soundspaces/SS2.md)

Plan section SS2:
- render the 685 A0/A1 ID RIRs at scattering 0 (control), 0.1, 0.3 and 0.6;
- run the locked model zero-shot on each, with the HT twin and measured rows in the same table;
- run the signal check;
- compute the fixed reading f(c) = (S − T) / (M − T).

Then `reports/soundspaces/SS2.md` with the reading at the top.

## 29. Stop — DONE (2026-12-28; summary at the top of STATUS)

Write a short summary at the top of STATUS and push: the SS1 outcome (control, direct-only, speed) and the SS2 reading
(f(c) and edge fraction per setting). Then stop.

## Decision (planner and author, 2026-12-28 evening)

SS2: SoundSpaces without scattering already doubles the error, so scattering is not supported as the cause, and the
model may depend on how reflections are rendered. Two follow-up checks, **evaluation only, no training**: plan
`reports/soundspaces/EXPERIMENTS_SOUNDSPACES.md`, amendment 2026-12-28 (evening).

## 30. W1: RT60-matched SoundSpaces — DONE (2026-12-28; PARTIAL, g 0.30; reports/soundspaces/W.md)

Plan section W1:
- for each configuration, scale the absorption so that the SoundSpaces RT60 matches the HT twin's;
- render scattering 0 and 0.3;
- evaluate them;
- apply reading g.

## 31. W2: reflection-waveform test on the HT twins — DONE (2026-12-28; control OK, PARTIAL, largest f 0.33; reports/soundspaces/W.md)

Plan section W2:
- build the image-source rebuild and run its control, which must be within 5° of the HT twin (otherwise BLOCKED, go to
  item 32);
- run variants V1–V4 and the signal check;
- evaluate them;
- apply reading f.

## 32. Stop — DONE (2026-12-28; summary at the top of STATUS)

Write `reports/soundspaces/W.md` with the W1 and W2 readings at the top, then a short summary at the top of STATUS.
Push, then stop.

## Decision (planner and author, 2027-01-01)

W1 and W2 were both partial: the model is sensitive to rendering, but no simulated change reproduces the measured
collapse. The author asks for the direct test: fine-tune the **full** model with SoundSpaces renderings added, and
check measured dEchorate. Plan: `reports/soundspaces/EXPERIMENTS_SS_FINETUNE.md`. **This is training listed by the
planner and the author.** The locked model stays untouched; the fine-tunes are new checkpoints.

## 33. F0: storage list and the SoundSpaces corpus (CPU) — DONE (2027-01-01; checks passed, 0.56 GB; reports/soundspaces/F0.md, F0_storage.md)

Plan section F0:
- list the large folders for the author (**delete nothing**);
- render 20 000 training geometries with SoundSpaces (k = 0.75, scattering U[0, 0.6], direct path too) in float16, in
  the corpus format;
- run the checks.

Then `F0.md` and `F0_storage.md`. If there is not enough space, write BLOCKED and wait. This is the only item that may
wait for the author.

## 34. F1: fine-tunes F-mix and F-ctrl (GPU) — DONE (2027-01-01; reading NO, guard passed; reports/soundspaces/F1.md)

Plan section F1:
- run the smoke test and fix S (at most 8 h per arm), and write S to STATUS before any run;
- run F-mix, then F-ctrl;
- evaluate both and the locked model: measured (685 ID + standard 748), HT twins, SoundSpaces dEchorate, and the
  synthetic test.

Then `F1.md` with the reading and the guard at the top.

## 35. Stop — DONE (2027-01-01; summary at the top of STATUS)

Write a short summary at the top of STATUS (the F1 reading, the guard, the key numbers) and push. Then stop.
