# Is adaptation limited by the measured data? Coverage, learning curve, loudspeaker type

For the worker. Written 2026-12-10 by the planner, agreed with the author. **Run everything in order without
waiting for the author or the planner.** Builds on the cross-validation (`reports/distill-cv/`): same pair files,
folds, teacher-error filter, trainable parts, losses, protocol, W&B project and reporting as there.

## 0. First: finish the cross-validation report

`reports/distill-cv/report.md` has not been written. Write it from the existing results (section 5 verdicts at
the top for D, L and DL, then the tables), push, and add a `STATUS.md` line.

## Why

All three arms (D, L, DL) remove the collapse and bring the error well below the constant, but order new source
positions correctly in only 8–9 of 12 units, while the teacher on the twin gets 11 of 12. The failures are shared
by all arms and cluster by fold and array, so the limit seems to lie in the training data (four positions per
fold, two loudspeaker types), not in the loss. This plan tests that claim in three ways that could each come out
against it.

## A. Interpolation against extrapolation (no GPU, existing predictions)

Use the per-RIR predictions of D, L and DL at step 5 000 for all 12 units, and the teacher on the twin.

For each held-out RIR (fold, array, room configuration, microphone, source), take the true angles of that fold's
training sources **at the same microphone and room configuration** (before the teacher filter):
- **inside** if the held-out true angle lies within [min, max] of those training angles, otherwise **outside**;
- **gap** = distance to the nearest training angle (degrees).

For each arm and for the teacher on the twin, report:
1. per-RIR median raw error for inside and outside, and in gap bins 0–10°, 10–20°, 20–40° and over 40°;
2. pairwise order accuracy for the held-out pair at each position, split by pair type: both inside, one
   outside, both outside;
3. the same for A0 and A1 separately.

**Reading, fixed in advance** (for D; L and DL reported alongside):
- "Coverage explains the failures" if order accuracy is at least 0.85 for both-inside pairs, at most 0.60 for
  pairs with at least one source outside, **and** the outside raw error is at least 1.5 × the inside raw error.
- If the teacher on the twin shows the same drop outside, it is a property of the model, not of the adaptation
  data. Say so explicitly.

## B. Loudspeaker type (no GPU, existing predictions)

dEchorate loudspeakers: directional S0, S1, S2, S3; omnidirectional S6, S7 (S8 excluded). For each of the 12 units,
list:
- the types of the two held-out sources: dir + dir, dir + omni, or omni + omni;
- whether each held-out type is present among the fold's training sources.

Give a table per arm: unit correct (yes/no), within-microphone r, raw error. Add one paragraph saying whether
failures go with a held-out type that is absent from training. Descriptive only (12 units).

## C. Learning curve over the number of training positions (GPU, the main test)

**Arm D only.**
- **Folds:** f1 (S0 + S1), f2 (S0 + S2) and f5 (S3 + S7), with the held-out pair fixed per fold.
- **Training sources:** the fold's other four sources form the pool. Train with **k = 1, 2 and 3** sources,
  **two subsets per k**, drawn with seed 2026 before any training (for k = 3, two of the four possible subsets).
  Write the subsets to `reports/data-limit/subsets.json` and report them before launching.
- **The k = 4 point** is the existing cross-validation D run of the same fold, **at its step-2 500 checkpoint**.
  The k = 0 point is the locked model.
- **Training:** exactly as the cross-validation D arm, except **2 500 steps** (cosine from 1e-4 to 1e-6 over
  2 500 steps). The teacher-error filter applies to the chosen subset.
- That is 3 folds × 3 k × 2 subsets = **18 runs**, about 2 h each, two GPUs in parallel: about 18 h.

**Evaluate** each run at step 2 500 on its fold's held-out pair, per array (6 units per k and subset):
- unit correct, order accuracy, within-microphone r, raw error (per-RIR median);
- the **coverage share**: the fraction of held-out RIRs that are "inside" in the sense of A, for this subset;
- the synthetic guard on the 1000-RIR subset.

**Pooled curve:** for k = 0, 1, 2, 3 and 4, the mean over the 6 units (and over both subsets) of the
within-microphone r, the share of units correct, and the raw error, each with its spread. Plot all three against
k, and the within-microphone r against the coverage share.

**Reading, fixed in advance:**
- **"Data-limited"** if the mean within-microphone r increases from k = 1 to k = 4, **and** the k = 4 value is at
  least 0.15 above the k = 2 value.
- **"Saturated"** if the k = 3 and k = 4 values are both within 0.05 of the k = 2 value.
- **"Unclear"** otherwise.

## D. Loudspeaker-type ablation (GPU, after C)

**Arm D, 2 500 steps.** Keep the number of training sources at three, and change only whether an
omnidirectional source is among them:

| fold (held out) | with an omnidirectional source | without |
|---|---|---|
| f5 (S3 + S7) | S0, S1, S6 | S0, S1, S2 |
| f4 (S3 + S6) | S0, S1, S7 | S0, S1, S2 |

That is 4 runs, about 4 h on two GPUs. Reuse a run from C if the identical subset already exists.

Evaluate on the held-out pair per array as in C, and separately on the **omnidirectional held-out source alone**:
per-RIR median raw error and edge fraction.

**Reading:** loudspeaker type matters if, in **both** folds, the "with" run beats the "without" run on the
omnidirectional held-out source by at least 10° raw.

## Weights & Biases

Project `rec-rir-localization`, group **`data-limit`**. Run names:
- learning curve: `lc-f<k>-n<number of sources>-s<subset>` (e.g. `lc-f2-n2-s1`);
- ablation: `spk-f<fold>-with` and `spk-f<fold>-without`.

Log the config (fold, held-out pair, training subset, counts after the filter), the training metrics and the
evaluations. Add a W&B table with the pooled curve, updated after each finished k. Use the key stored on the host;
never print or commit it.

## Reporting

- **One report:** `reports/data-limit/report.md`, with the A, B, C and D readings at the top, then the tables
  and plots (error against gap; the learning curve; within-microphone r against coverage), exact commands and the
  commit hash.
- **As you go:** push A and B as soon as they are done (`reports/data-limit/AB.md`). Add a `STATUS.md` line per
  finished run. Update `reports/data-limit/interim.md` after each finished k.
- **Blockers:** if something blocks, record it in `STATUS.md`, skip ahead, and come back to it at the end.
- **Afterwards:** continue with the R6 source-holdout folds (handoff task 4). No other training without the
  author's go-ahead.
