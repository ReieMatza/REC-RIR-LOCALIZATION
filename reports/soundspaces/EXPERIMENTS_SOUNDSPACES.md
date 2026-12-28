# Does a scattering and diffraction simulator reproduce the measured failure? (SoundSpaces 2.0)

For the worker. Written 2026-12-28 by the planner, agreed with the author. **No training in this plan.**

## Why

On measured dEchorate RIRs the locked model collapses: about 75° raw error, with most predictions at 0° or 180°. On
image-source twins of the same geometry it works (21.5°). The failure sits in the first 5–50 ms of the measured
response, and the suspected cause is non-specular early energy (scattering, diffraction). Directivity,
frequency-dependent walls, air absorption and device response were tested and did not reproduce the collapse.
Scattering was never tested, because the cut-and-paste hybrids introduced artifacts.

SoundSpaces 2.0 (Chen et al., NeurIPS 2022, arXiv 2206.08312) renders RIRs by bidirectional path tracing
(RLR-Audio-Propagation). It models scattering through each material's scattering coefficient, as well as
diffraction, frequency-dependent absorption and directivity, and it supports shoebox rooms through an API.

The question here: **does the locked model fail on SoundSpaces twins the way it fails on measured recordings?**
- If it does, SoundSpaces captures the cause. That would open two routes: distillation over many synthetic positions,
  and retraining on a more realistic corpus. Neither is in this plan; the planner and the author decide after it.
- If it does not, we stop.

## Fixed rules

1. Never modify the locked model, the locked corpus or any data tree in place. New trees go to new folders.
2. Install SoundSpaces and its dependencies in a **separate environment** (for example
   `/storage/reie/.venv_soundspaces` or a conda env under `/storage/reie/`), never in the project venv.
3. The scattering settings are fixed below. No other parameter is tuned after seeing a model result.
4. Code under `scripts/soundspaces/`; reports under `reports/soundspaces/`; data under
   `/storage/reie/data/soundspaces/`.
5. CPU work may run while the GPU is idle or busy; the evaluations need the GPU briefly.

## SS1. Feasibility (no model)

1. **Install.** Use RLR-Audio-Propagation, from the SoundSpaces 2.0 repositories (`facebookresearch/sound-spaces`,
   `facebookresearch/rlr-audio-propagation`). Use the standalone audio-propagation binding if it can render a
   shoebox without Habitat-Sim; otherwise install Habitat-Sim with audio in the separate environment. Record versions
   and the exact install commands in `SS1.md`.
2. **The dEchorate shoebox.** Build a box mesh of the dEchorate room, 5.705 × 5.965 m, at the **HT height 2.5 m**
   (the clamped height, as for the HT twins of stage 1b.2 in `reports/id-distill/EXPERIMENTS_ID_DISTILL.md`). Give each
   of the 6 surfaces its own material.
   - **Absorption:** for each room configuration, the per-surface absorption coefficients the HT twin generator used
     for that configuration. Apply them flat across all frequency bands, so that the only new physics is scattering
     and diffraction.
   - **Source and receiver:** omnidirectional, at the positions in the A0/A1 pair files. Sample rate 16 kHz, or
     render higher and resample to 16 kHz.
3. **Control.** With scattering coefficient 0 and diffraction off, render 50 A0/A1 RIRs (spread over sources and
   configurations) and compare with their HT twins:
   - arrival time of the direct sound and of the first-order reflections (tolerance 0.25 ms);
   - energy decay and RT60 (from the energy decay curve);
   - early energy (0–5 ms and 5–50 ms after the direct sound, relative to it).

   Say whether the two simulators agree. **If the direct or first-order arrivals disagree by more than 0.25 ms in more
   than 10 % of the RIRs, write BLOCKED with the numbers and stop:** the geometry or units are wrong.
4. **Direct path only.** Find out whether a direct-sound-only RIR can be rendered (reflections off). Our corpus needs it
   for the clean target. Report yes or no and how.
5. **Speed.** RIRs per second for one dEchorate RIR at the high-quality and the high-speed settings, with 1 and with
   all available threads.

Write `reports/soundspaces/SS1.md`, add a STATUS line and push.

## SS2. Reproduction test (evaluation only)

**RIRs:** all **685 in-distribution A0/A1 RIRs** (the stage-1 ID set), rendered with SoundSpaces as in SS1, at four
**scattering coefficients** applied to all surfaces: **0** (control, diffraction off), and **0.1, 0.3, 0.6**
(diffraction on). Everything else is as in SS1. Peak-normalise and align exactly as the HT twins.

**Evaluation:** the locked model, zero-shot, with the clamped metadata of amendment B1 (as for the HT twins). Use the
E1 protocol: 20 clips per RIR, SNR 20 dB, seed 42, `reie_validation_speech_quick.txt`, `reie_train_noise.txt`.
In **one table**, from the same evaluation code, report:
- the four SoundSpaces settings;
- the **HT twin** (image-source);
- the **measured** RIRs (clamped metadata).

Per row: raw angle, folded angle, distance, edge fraction, within-microphone r (per-RIR medians, as in E1),
and units correct (by array × source cell, as stage 1b). Also give a per-source × array table for the setting with
the largest change.

**Signal check** (no model), for the same rows: median over RIRs of the energy in 0–5 ms and in 5–50 ms after the
direct sound, relative to the direct sound, in full band and above 4 kHz. Say which SoundSpaces setting is closest to
the measured RIRs on these numbers.

### Reading (fixed in advance)

Let T = raw angle error on the HT twin, M = on the measured RIRs and S(c) = on SoundSpaces with scattering c, all
from the same evaluation run. Let f(c) = (S(c) − T) / (M − T).

- **Control:** |S(0) − T| ≤ 5° and edge fraction within 0.1 of the twin's. If not, write "control off" at the top. The
  reading below is still computed, but it is marked as confounded.
- **Reproduces:** for at least one c in {0.1, 0.3, 0.6}, f(c) ≥ 0.6 **and** edge fraction ≥ 0.4.
- **Partial:** the best f(c) is between 0.3 and 0.6, or f(c) ≥ 0.6 with edge fraction < 0.4.
- **Does not reproduce:** the best f(c) < 0.3.

Report f(c) and the edge fraction for every c, and the per-cell comparison with measured: in which cells SoundSpaces
moves the error toward the measured error.

Write `reports/soundspaces/SS2.md` with the reading at the top, then a STATUS summary. **Then stop.** What follows
(synthetic distillation over many positions, or a more realistic training corpus) is decided by the planner and
the author.

## Amendment 2026-12-28 (evening): two follow-up checks, evaluation only

SS2 found that SoundSpaces **without scattering** already doubles the error (68.3° against 32.2° on the HT twin), even
though its early energies are the closest to measured we have had. Two explanations are tested, both without
training.

### W1. Is it the decay-time mismatch?

The engine decays faster than the HT twins (median RT60 0.151 s against 0.221 s at the same absorption), while the
model is told the twin's RT60. The B1 clamp (RT60 ≥ 0.2 s) prevents lowering the metadata, so the audio is matched
to the metadata instead:

- For each room configuration, scale the absorption coefficients of all six surfaces by one factor k, so that the
  median EDC-based RT60 (as in SS1) of the SoundSpaces RIRs equals that of the configuration's HT twins within 5 %.
  Search k on **10 RIRs per configuration**, then render all 685.
- Rows: scattering **0** and **0.3**, the scaled reflection level of SS2, metadata as in SS2. Same evaluation, same
  table format, next to the SS2 rows of the same scattering, the HT twin and measured. Report k per configuration and
  the matched RT60.

**Reading (fixed in advance)** at scattering 0. Let S_old = 68.3° (SS2) and S_new = the RT60-matched result.
g = (S_old − S_new) / (S_old − T), with T = 32.2°.
- **Explains:** g ≥ 0.6.
- **Does not explain:** g ≤ 0.2.
- Otherwise: **partial.**

### W2. Does the model depend on the waveform of each reflection?

Keep every reflection's arrival time and energy, and change only its waveform.

- **Rebuild.** For each HT twin, compute the image sources of the HT shoebox (the generator's geometry and per-wall
  reflection coefficients, β = √(1 − α)) that arrive within 50 ms after the direct sound. Render each one with the
  generator's fractional-delay pulse (the same windowed sinc as gpuRIR), with amplitude Π β / distance. After 50 ms,
  use the HT twin itself, with a 2 ms crossfade. Normalise as the HT twins.
- **Rebuild control (must pass):** the locked model's raw error on the rebuild must be within 5° of the HT twin's
  (32.2°). If not, write BLOCKED for W2 with the numbers and go to item 32.
- **Variants.** Each changes the reflections only; the direct sound (±0.5 ms) is untouched. All random draws use
  `numpy.random.default_rng(31)`, per RIR in a fixed order.
  - **V1, random sign:** every reflection within 50 ms is multiplied by +1 or −1 at random.
  - **V2, burst:** every reflection within 50 ms is replaced by a 0.5 ms Hann-windowed white-noise burst of the same
    energy, centred at its arrival time.
  - **V3, phase scramble:** the 0–50 ms part after the direct sound keeps its magnitude spectrum and gets a random
    phase (2 ms crossfades at both ends).
  - **V4, random sign, first 5 ms only:** V1 applied only to reflections arriving within 5 ms after the direct sound.
- **Signal check:** the energy in 0–5 ms and 5–50 ms (full band and above 4 kHz) of every variant against the rebuild,
  median over RIRs. V1, V2 and V4 must agree within 0.5 dB, which confirms that only the waveform changed.
- **Evaluation:** the locked model, zero-shot, on the rebuild and V1–V4. Use the SS2 protocol and metadata (clamped,
  as the HT twins), in one table with the HT twin and measured. Report raw, folded, distance, edge fraction,
  within-microphone r and units correct, plus the per-cell table for the variant with the largest change.

**Reading (fixed in advance).** For each variant, f = (S_v − R) / (M − R), where R = the rebuild and M = 81.1°
(measured), all from the same evaluation run.
- **Waveform-sensitive:** at least one variant has f ≥ 0.5.
- **Insensitive:** all variants have f < 0.2.
- Otherwise: **partial.**

Report the edge fraction next to f. It shows whether the failure looks like the measured one (edge 0.71).

### Report

`reports/soundspaces/W.md`, with both readings at the top, then the tables. STATUS summary. **Then stop.** Whether a
new model is trained with waveform randomization or several simulators is decided by the author and the co-author.
