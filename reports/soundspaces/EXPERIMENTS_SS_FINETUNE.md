# Does training on SoundSpaces renderings help on measured recordings?

For the worker. Written 2027-01-01 by the planner, agreed with the author. **This plan trains models**: two fine-tunes
of the full model, starting from the locked checkpoint.

## Why

The locked model is sensitive to how reflections are rendered. A second simulator (SoundSpaces) of the same room
doubles its error, and random reflection signs alone cost 14°. No simulated change reproduces the measured collapse
(`reports/soundspaces/SS2.md`, `W.md`). Training on two rendering styles may still make the model rely on cues that
survive rendering differences, and so make it more robust to measured recordings. This is the direct test.

**All layers are trained.** Heads-only or backbone-only adaptation on a few measured recordings memorises. Here the
training data is synthetic and large (the 100 000-RIR locked corpus plus about 20 000 SoundSpaces renderings), as in
the original training.

## Fixed rules

1. Never modify the locked checkpoint, config or corpus. New checkpoints go to new folders.
2. **Nothing under `/storage` is deleted by the worker.** Stage F0 lists what could be freed; the author deletes.
3. The designs, steps and readings below are fixed before any training. Both arms use the same budget.
4. Code under `scripts/ss_finetune/`; reports under `reports/soundspaces/`; data under
   `/storage/reie/data/soundspaces/corpus/`; runs under `/storage/reie/experiments/ss-finetune/`. W&B group
   `ss-finetune`.

## F0. Storage and the SoundSpaces corpus (CPU)

1. **Storage.**
   - Report the free space on `/storage`.
   - List every folder under `/storage/reie/data/rec-rir/` and `/storage/reie/experiments/` larger than 5 GB, with its
     size, its last modification date, and whether any current report or the locked model uses it.
   - Mark as **protected**: the locked corpus, the locked checkpoint, everything E1/D and the plans since stage 3 use,
     and `dechorate-*`.
   - Write the list to `reports/soundspaces/F0_storage.md` and push it. **Do not delete anything.**
2. **Renderings.** Draw **20 000** geometries from the locked corpus **training** list (`numpy.random.default_rng(101)`,
   without replacement). For each, render with SoundSpaces (the SS2 environment and code):
   - the same room dimensions, source and microphone positions;
   - the per-wall absorption the locked generator derived for that RIR, multiplied by **k = 0.75** (the median W1
     factor);
   - the **scattering coefficient** drawn per RIR from U[0, 0.6] (same rng);
   - the SS1/SS2 corrections (reflection speed of sound 339.5 m/s, reflection level × 1/√π);
   - the engine's **default ray count**.

   Also render the **direct-path-only** response for each. Write both in the locked corpus's file format and folder
   layout, as **float16**, truncated where the corpus truncates. Add a training list, and keep the metadata (7
   entries) and labels exactly those of the source geometry.
3. **Checks.**
   - On 100 renderings, compare the EDC-based RT60 with the RT60 label (median and IQR of the ratio).
   - Listen-free sanity: the direct sound arrives within 0.25 ms of the geometric delay.
   - Report the storage used.

   If the free space is too small for the renderings even in float16, write BLOCKED with the numbers and the F0 list,
   and wait for the author to free space (item 33 only).

Write `reports/soundspaces/F0.md`, add a STATUS line and push.

## F1. Two fine-tunes from the locked checkpoint (GPU)

**Both arms:**
- Start from the locked `best.tar` with its config: the same architecture, **all parameters trainable**, the same
  losses and weights (clean, reverb, reconstruction, angle, radius), label smoothing, dropout and FiLM.
- AdamW, lr 1e-4, cosine decay to 1e-6. **Effective batch as the locked config**, reached with gradient accumulation on
  one GPU.
- **Steps:** one fixed number S for both arms. Set S from a 100-step smoke test so that one arm takes **at most 8
  hours**, and record it in STATUS **before** the first arm starts.
- Validation every S/10 steps on the locked validation list: logged, never used for selection. The **last step** is
  judged.
- Seed 2024.

**The arms:**
- **F-mix:** each training sample is drawn half from the locked corpus and half from the SoundSpaces corpus of F0,
  with the speech, noise and SNR sampling of the locked trainer.
- **F-ctrl:** the locked corpus only, with the same steps and everything else identical. It separates the effect of
  SoundSpaces from that of training longer.

**Evaluation** of both arms and the locked model, in one table, with the same code:
- **Measured dEchorate:** the 685 A0/A1 in-distribution RIRs, clamped metadata, E1 protocol (20 clips per RIR, SNR
  20 dB, seed 42). Report raw, folded, distance, edge fraction, within-microphone r and units correct (as SS2). Also
  give the standard 748-RIR dEchorate protocol as a reference row.
- **HT twins** of the same 685 RIRs.
- **SoundSpaces dEchorate renderings:** the W1 RT60-matched set, scattering 0 and 0.3. These are not in training;
  F0 draws only from the corpus list.
- **Standard synthetic test:** 5 000 clips, C2 lists, seed 2024, angle and distance.

## Readings (fixed in advance)

On the measured 685 RIRs, **F-mix against F-ctrl**:
- **Helps:** the raw angle error is lower by **≥ 10°** and the edge fraction is **at most half** of F-ctrl's.
- **Partial:** the raw angle error is lower by 5–10°, or ≥ 10° lower without halving the edge fraction.
- **No:** otherwise.

**Guard:** the standard synthetic angle error of F-mix must be ≤ **21.56°** (locked + 2°). If it is higher, F-mix is
reported as **invalid** for the paper, whatever the reading.

**Descriptive:** F-ctrl against the locked model (the effect of training longer); F-mix on the SoundSpaces renderings
(did it learn them?); within-microphone r and units correct on measured.

**What follows:** if **helps** or **partial**, the planner and the author decide whether to run E1 arm D on top of
F-mix. Adopting it would change the paper's model, which is the author's and co-author's decision.

## Report

`reports/soundspaces/F1.md`, with the reading and the guard at the top, then the table. Then a STATUS summary and stop.
