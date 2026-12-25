# Is the number of measured positions the limit? Extra data (P0) and the learning curve (K)

For the worker. Written 2026-12-22 by the planner, agreed with the author.

## Why

Every attempt to make distillation stronger by giving the model more freedom made it worse on held-out loudspeakers:
L-full, the new embedding stages (item 21) and D-clean. The working hypothesis is that the limit is the number of
measured source–microphone geometries: about 5 loudspeakers × 2 arrays per E1 fold. This plan does two things:
- **P0** prepares more measured data with known geometry (CPU, no training). It runs now, alongside L-full.
- **K** tests the hypothesis with data we already have (GPU, after L-full): does D get better when it trains on more
  positions, and worse with fewer?

The next step depends on K. If K is positive, a D-big run with the P0 data follows. If K is flat, the experiments
close.

## Fixed rules

1. Never modify the locked model or any existing data tree. Downloads go to new folders.
2. Everything not stated here is **exactly as E1 arm D** (`reports/id-distill/EXPERIMENTS_ID_DISTILL.md` stage 4,
   amendments B and C):
   - the six folds of `reports/id-distill/e1_folds.json`, the stage-3 filtered A0/A1 HT pairs, clamped metadata;
   - 5 000 steps, AdamW lr 1e-4 cosine to 1e-6, effective batch 4, 50 % synthetic replay;
   - heads and FiLM generators frozen, BatchNorm in eval mode;
   - the held-out test sets and the evaluation (20 clips per RIR, SNR 20 dB, seed 42), judged at step 5 000.
3. Readings are fixed below and applied as written.
4. Code under `scripts/positions/`; reports under `reports/positions/`; W&B group `positions`.

## P0. Extra measured data with known geometry (CPU; no training)

**Datasets**, each downloaded raw to `/storage/reie/data/external/<name>/`:
- **MIRaGe** (Bar-Ilan lab):
  - all **out-of-grid (OOG)** positions, all arrays, all reverberation settings;
  - from the dense grid, only its **centre point**, so that 4 104 near-identical positions do not flood the set.
- **MeshRIR**, subset **S32-M441** (32 sources, 441 microphone points in a 2-D square).
- **C4DM**, **classroom** omnidirectional RIRs only (130 positions). The Great Hall and the Octagon are not shoeboxes;
  skip them.
- **ACE corpus**: all rooms, all array channels. Positions come from the published microphone-arrangement document.

**Per dataset:**
1. **Geometry.** Find the room dimensions and the source and microphone coordinates, and say where they come from
   (paper, file names, documents). If a dataset has no usable coordinates, or its room is clearly not a shoebox, write
   that and skip the dataset. Rotate into our frame (the wall closest to the microphone at y = 0) as in
   `reports/twin-adapt/phase1.md`.
2. **Metadata.** The 7 entries as in phase 1. RT60: the dataset's annotated value per configuration if it has one,
   otherwise the median over the configuration's RIRs estimated from the energy decay curve, as done for BUT. Apply the
   B1 clamps (height ≥ 2.5 m, RT60 ≥ 0.2 s) as everywhere.
3. **Measured RIRs.** Resample to 16 kHz. Use the same trimming, alignment and normalisation as `build_pair_files.py`.
4. **Twins.** Simulate the HT twin of each RIR with the phase-1 pipeline (`gen_dechorate_twin_rirs.py`, or a copy
   adapted to the new geometry format). Build pair files in `/storage/reie/data/twin-adapt-pairs/<name>/`.
5. **Gates**, as in phase 1:
   - the **2 ms direct-sound rule**;
   - **room-parameter equality** (`MyDataset._extract_room_params` against the pipeline's values, 100 pairs);
   - the stage-1 **in-distribution rules**, as a label only: every pair is kept, marked ID or OOD.

**Report** `reports/positions/P0_data.md`. For each dataset:
- licence;
- RIRs downloaded and pairs written;
- pairs kept after the 2 ms rule, and the ID count;
- **distinct geometries**: (source position × microphone position × room) kept, ignoring reverberation settings;
- histograms of true angle, source distance, microphone-to-wall distance, RT60 and room dimensions;
- what was skipped and why.

Put a total line at the top: new kept geometries and pairs, against dEchorate A0/A1's 14 array × loudspeaker cells.

**Gate D0 (descriptive):** P0 counts as **usable for D-big** if at least **100 new kept geometries** pass the 2 ms
rule.

Disk: check the free space first, and do not download more than the datasets above need. If a download is blocked,
write BLOCKED for that dataset only and continue with the others.

## K. The learning curve (GPU, after L-full)

All K runs use arm D of E1. They differ only in which real training pairs they get.

**K-fewer: fewer training loudspeakers.**
- Every E1 fold has 4–5 training loudspeakers (`e1_folds.json`, key `train`). For each fold, draw **one** subset of
  **k = 3** and **one** subset of **k = 4** of them, with `numpy.random.default_rng(7000 + fold)`. Draw k = 4 first,
  then k = 3 from that k = 4 subset, so the subsets are nested.
  - If a fold has exactly 4 training loudspeakers, its k = 4 run is the existing E1 run.
  - If a subset leaves an array with fewer than 2 loudspeakers of ≥ 10 pairs, draw again with the next rng draw.
  - Record the subsets in `reports/positions/K_subsets.json` before any run starts.
- The training pairs are the stage-3 A0/A1 pairs of those loudspeakers only. The test sets are unchanged.
- Training seed 2024. That is **12 runs** at most (6 folds × k = 3, 4).
- The "all" point is the existing E1 arm D, seed 2024 (mean r +0.451, 9/12 units).

**K-more: more microphone positions (dEchorate arrays 2–5 added).**
- Real training pairs:
  - **group G1:** the fold's E1 training pairs (A0/A1);
  - **group G2:** the `dechorate-arrX` pairs (A2–A5) that pass the 2 ms rule. In each fold, **remove the fold's two
    held-out loudspeakers from G2**. S8 pairs that pass the rule may stay, as in E1. Use the true metadata, with B1
    clamps only. The microphone-to-wall distance of A2–A5 is outside the training range: keep it, and do not clamp.
- Use `train_distill.py --pairs <file> --balance group --kl-groups G1`. The real clip is drawn half from G1 and half
  from G2. L_KL + L_emb + L_trunk apply on G1, and L_emb + L_trunk on G2, as in D-big.
- Training seeds 2024 and 2025: **12 runs** (6 folds × 2 seeds). Compare with E1 arm D of the same seeds.

**Order:** K-more seed 2024 (all folds), then K-fewer k = 3 and k = 4, then K-more seed 2025. Run two in parallel, one
per GPU. Update `reports/positions/K_interim.md` after every pair. STATUS line per pair: per unit, correct, r and raw,
next to E1 D of the same fold and seed.

**Measures:** as E1 (within-microphone r, units correct, reversals, raw, folded, distance, edge, memorisation,
synthetic guard ≤ locked + 2°, fair median), plus the held-out cleaning gap (L_trunk / L_emb / L_KL) as in D-clean.

## Readings (fixed in advance)

**K-A. Fewer positions hurt** if both:
- mean r (12 units, seed 2024) is ordered k = 3 < k = 4 < all, and all − (k = 3) ≥ **+0.15**;
- units correct are non-decreasing from k = 3 to all.

If all − (k = 3) < +0.05: **flat**. Otherwise: **unclear**.

**K-B. More positions help** if all of:
- mean r of K-more minus E1 D, averaged over seeds 2024 and 2025, is **≥ +0.10**, and positive in both seeds;
- units correct (out of 24) are not lower than E1 D's;
- reversals are not higher than E1 D's.

Otherwise: **not shown**.

**Guard:** every run must have a synthetic error ≤ 21.56°. A run outside it is invalid and is reported as such.

**What follows (decided now):**

| K-A | K-B | Next step |
|---|---|---|
| fewer positions hurt, or K-B shown | (either) | D-big with the P0 data (the planner writes it) |
| flat | not shown | Close the experiments and write the real-data section with current results |
| any other combination | | The planner and the author decide |

## Report

`reports/positions/K.md`, with at the top:
- K-A, K-B and the guard;
- the curve: mean r, units correct and raw for k = 3, k = 4, all (seed 2024) and K-more (seeds 2024 and 2025), with E1 D;
- per-unit tables as in `e1.md`.

Then a STATUS summary.

## Amendment 2026-12-24: HT twins for group G2

In K-more, the A2–A5 metadata is clamped (height 2.5 m, RT60 ≥ 0.2 s), as in E1. The previous worker used the stored
twins, which were simulated at the true height and RT60. The teacher therefore received twin audio that disagrees with
its metadata. In E1 the twins were re-simulated with the clamped values (HT twins), so that audio and metadata agree.

**Change:** G2 uses **HT twins** made exactly like the A0/A1 HT twins (QUEUE item 24b). Any K-more run trained with
the stored twins is invalid and is rerun. Nothing else changes: same pairs, same readings.

## Amendment 2026-12-25: training-pair gap check (TG) and L-more

Two additions, agreed with the author after the first 10 K runs. The held-out trunk gap stays at 0.52–0.53 in every
D-type arm (E1 D, the composites, K-more, K-fewer), with more data and with less. Distillation removes only about
15–20 % of it, against about 90 % of the embedding gap.

### TG. Is the trunk gap a floor or a generalization gap? (evaluation only)

- **Checkpoints** (step 5 000, seed 2024):
  - E1 arm D, folds 1–6;
  - D-clean, folds 1–6;
  - K-more, folds 1–6;
  - K-fewer k = 3, every fold that is finished when TG runs;
  - the locked model (zero-shot).
- **Pairs:** each fold's **training** pairs, exactly the set that checkpoint trained on:
  - E1 D and D-clean: the fold's E1 training pairs;
  - k = 3: its subset;
  - K-more: G1 and G2, reported separately;
  - the locked model: the E1 training pairs of each fold, plus G2.
- **Protocol:** the same as the held-out cleaning gap in `reports/id-distill/dclean.md`: 4 clips per pair, SNR 20 dB,
  seed 42, **validation** speech, training noise, student on the measured clip against the locked model on the HT
  twin. The pairs (RIRs) have been seen in training; the speech has not.
- **Report per fold × checkpoint:**
  - L_trunk, L_emb and L_KL on the training pairs, next to the same checkpoint's held-out values and the locked
    model's zero-shot values on the same pairs;
  - the trunk removal fraction on the training pairs: (zero-shot − trained) / zero-shot.

**Reading (fixed in advance), on E1 arm D, pooled over the six folds:** let R = training-pair L_trunk / held-out
L_trunk.
- **R ≥ 0.85: floor.** The student cannot remove that part of the difference even on RIRs it has seen. More data will
  not fix it.
- **R ≤ 0.60: generalization gap.**
- Otherwise: **mixed.**

Report the same R for D-clean, K-more (G1) and k = 3 as descriptive.

### L-more. More positions with true labels

- **E1 arm L exactly:**
  - true localization labels;
  - the same trainable parts and frozen parts as E1 arm L;
  - 5 000 steps, effective batch 4, 50 % synthetic replay;
  - the same test sets and evaluation.
- **Real training pairs:**
  - **G1:** the fold's E1 training pairs;
  - **G2:** the 1 455 A2–A5 pairs, with the fold's held-out loudspeakers removed. True labels and metadata as in the
    pair files, B1 clamps. No twin is used, so the twin version does not matter.
- `--balance group`: the real clip is drawn half from G1 and half from G2. Use the true-label losses on both groups, as
  in L-big.
- Training seeds **2024 and 2025: 12 runs.** W&B runs `lmore-f<k>-s<seed>`.

**Reading L-A (fixed in advance): more positions help with labels** if all of:
- mean r (12 units) of L-more minus E1 arm L of the same seed, averaged over 2024 and 2025, is **≥ +0.10**, and
  positive in both seeds;
- units correct (out of 24) are not lower than E1 L's;
- reversals are not higher.

Otherwise: **not shown**.

Guard as K. Descriptive: L-more against E1 D and K-more, memorisation, raw error.

**What follows:** if L-A is shown, the planner and the author decide (a labelled D-big / L-big with the P0 data becomes
a candidate). Otherwise L-A does not change the table above.
