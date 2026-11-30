# RIR peak editor

A small web app for one measured dEchorate RIR at a time. It shows the measured RIR next to its simulated
twin, lets you attenuate chosen parts of the measured RIR (or replace them with the twin), and evaluates the
locked model on the original, the edited and the twin RIR with the same speech and noise clips.

## Start it on the cluster

```bash
cd /storage/reie/REC-RIR-LOCALIZATION          # the repo checkout with this folder
pip install gradio plotly                      # once; scipy and soundfile are already used by the repo
python tools/rir_editor/rir_editor_app.py --device cuda:0 \
    --reference-csv <per_entry_preds.csv of the standard measured dEchorate evaluation>
```

On your laptop open a tunnel and the page:

```bash
ssh -L 7860:localhost:7860 reie-ssh4
# then browse to http://localhost:7860
```

The app listens on 127.0.0.1 only, so nothing is exposed beyond the tunnel.

Defaults (all can be changed on the command line, see `--help`): locked checkpoint and config, measured tree
`/storage/reie/data/dechorate-arr01`, twins `exact` and the T0b trees (`C0` = wall pattern, `FA`, `FAE`) if
they exist, 20 clips, SNR 20 dB, seed 42, speech `config/reie_validation_speech_quick.txt`, noise
`config/reie_train_noise.txt`, speed of sound 345.844 m/s.

## Using it

1. Choose room configuration, microphone, source and twin, then **Load**.
2. The upper plot is the amplitude relative to the direct sound and the lower plot the envelope in dB, both in
   ms after the direct sound. Measured is grey, the twin dotted blue (shifted so the direct sounds coincide and
   scaled to the same direct amplitude), the edited RIR red. Dashed purple lines are first-order reflections
   from the geometry, purple ticks higher orders. Detected peaks are marked green (an image of order up to the
   chosen limit lies within the tolerance) or orange (none does).
3. The peak table lists every detected peak with its level, the nearest image arrival and the twin's level at
   that time.
4. Edit the **Edits** table: one row per region, times in ms after the direct sound.
   - `gain`: multiply the region by `gain_db` (e.g. −20).
   - `twin`: replace the region by the aligned twin.
   - `fade_ms`: raised-cosine fade outside the region (default 0.25 ms).
   **Add unexplained peaks as edits** fills the table with one `gain` row per orange peak up to the chosen time.
   **Apply (preview)** shows the result.
5. **Evaluate model** runs the model on measured, edited and twin. The table gives median prediction, raw and
   mirror-folded angle error, distance error and the share of clips predicted at the edges (0–10° or 170–180°).
   The plot shows the posterior averaged over the clips, with the true angle and its mirror.
6. **Save edit and results** writes `edit.json` (pair, edits, protocol, per-clip predictions) and `edited.wav`
   to `--out-dir`.

## Things to know

- The edit acts on the 16 kHz RIR the model sees. A `gain` edit scales *everything* in the region, including
  any wall reflection that overlaps it.
- Matching peaks to images is only meaningful early. In this room about 270 images arrive within 50 ms, so with
  all orders every peak "matches" something; the default limit is order 2.
- The clips come from `scripts/eval_but.py::ButRirDataset` at the same dataset index as the full evaluation.
  With `--reference-csv`, the app checks that its "measured" predictions are identical to that evaluation and
  says so under the results table. If they differ, the protocol does not match the reference run.
- One pair is 20 clips: a few degrees of change is within noise. Look for large shifts, especially the
  posterior moving away from the edges.
- `--mock` replaces the model with random predictions around the truth, for trying the interface without a
  GPU. The page says so in bold.

## Command line, no interface

```bash
python tools/rir_editor/rir_editor_app.py --selftest --pair dEchorate_011111/A0_M02/S1 \
    --twin exact --edit gain,4.0,6.0,-20 --edit twin,8,20,0 --reference-csv <csv>
```
