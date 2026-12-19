# E2: interim

Plan: `EXPERIMENTS_ID_DISTILL.md` stage 5 with amendment C3. Teacher and start: locked `best.tar`; training seed 2024; 5 000 steps, effective batch 4; real half of every batch 50 % dEchorate pairs / 50 % BUT pairs of the fold's training rooms. Evaluation: held-out room's measured ID RIRs, 20 clips per RIR, SNR 20 dB, seed 42. Units: one per fold. Reported without a verdict.

## Per fold and arm (step 5 000)

- **C236, arm D:** held-out sources ordered NOT correctly (order accuracy 0.38 over 21 pairs), within-mic r -0.24 (zero-shot +0.17, twin +0.97); raw 31.8° against the training-label constant 47.4° and zero-shot 35.8° (below the constant, below zero-shot); synthetic guard 19.24°.
- **C236, arm L:** held-out sources ordered NOT correctly (order accuracy 0.24 over 21 pairs), within-mic r -0.20 (zero-shot +0.17, twin +0.97); raw 36.4° against the training-label constant 47.4° and zero-shot 35.8° (below the constant, not below zero-shot); synthetic guard 17.75°.
- **L212, arm D:** held-out sources ordered correctly (order accuracy 0.83 over 6 pairs), within-mic r +0.83 (zero-shot +0.93, twin +0.99); raw 27.2° against the training-label constant 42.6° and zero-shot 23.5° (below the constant, not below zero-shot); synthetic guard 19.28°.
- **L212, arm L:** held-out sources ordered correctly (order accuracy 0.83 over 6 pairs), within-mic r +0.69 (zero-shot +0.93, twin +0.99); raw 33.1° against the training-label constant 42.6° and zero-shot 23.5° (below the constant, not below zero-shot); synthetic guard 18.83°.

## All numbers

Zero-shot = locked model on the measured RIRs; twin = locked model on their `exact` twins (stage 1 predictions); constant = median of all the fold's training labels; metadata swap = room metadata of another training room (fixed seeded choice, `e2_folds.json`); memo = training pairs, 5 clips; guard = first 1 000 synthetic test clips (locked 19.26°).

| fold | model | RIRs | ordered correctly | order acc | pairs | within-mic r | raw (°) | raw, RIR median | folded | distance (m) | edge | constant raw | constant distance | twin raw (ceiling) | metadata swap raw | swap r | memo raw dEchorate | memo raw BUT | guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C236 | zero-shot (locked) | 16 | no | 0.43 | 21 | +0.17 | 35.8 | 31.4 | 30.7 | 1.16 | 0.06 | 47.4 | 1.19 | 9.5 | – | – | – | – | 19.26 |
| C236 | D step 2500 | 16 | no | 0.38 | 21 | -0.28 | 33.2 | 34.3 | 28.0 | 0.91 | 0.06 | 47.4 | 1.19 | 9.5 | 34.0 | +0.05 | 16.9 | 13.7 | 19.30 |
| C236 | D step 5000 | 16 | no | 0.38 | 21 | -0.24 | 31.8 | 33.9 | 27.1 | 0.93 | 0.06 | 47.4 | 1.19 | 9.5 | 34.1 | +0.03 | 16.8 | 11.4 | 19.24 |
| C236 | L step 2500 | 16 | no | 0.29 | 21 | -0.26 | 36.1 | 37.3 | 31.5 | 0.89 | 0.31 | 47.4 | 1.19 | 9.5 | 33.5 | +0.24 | 11.6 | 9.3 | 18.87 |
| C236 | L step 5000 | 16 | no | 0.24 | 21 | -0.20 | 36.4 | 36.9 | 31.5 | 0.89 | 0.31 | 47.4 | 1.19 | 9.5 | 34.1 | +0.25 | 9.9 | 7.5 | 17.75 |
| L212 | zero-shot (locked) | 10 | yes | 0.83 | 6 | +0.93 | 23.5 | 20.8 | 15.7 | 1.21 | 0.20 | 42.6 | 0.73 | 10.9 | – | – | – | – | 19.26 |
| L212 | D step 2500 | 10 | yes | 0.83 | 6 | +0.86 | 27.2 | 22.8 | 19.8 | 0.93 | 0.00 | 42.6 | 0.73 | 10.9 | 36.8 | +0.23 | 17.0 | 13.5 | 19.84 |
| L212 | D step 5000 | 10 | yes | 0.83 | 6 | +0.83 | 27.2 | 24.2 | 20.2 | 0.91 | 0.00 | 42.6 | 0.73 | 10.9 | 37.8 | +0.21 | 16.5 | 11.0 | 19.28 |
| L212 | L step 2500 | 10 | yes | 0.83 | 6 | +0.69 | 32.9 | 29.7 | 22.1 | 1.29 | 0.00 | 42.6 | 0.73 | 10.9 | 37.8 | -0.00 | 10.4 | 7.8 | 18.72 |
| L212 | L step 5000 | 10 | yes | 0.83 | 6 | +0.69 | 33.1 | 27.6 | 21.6 | 1.27 | 0.00 | 42.6 | 0.73 | 10.9 | 40.2 | +0.01 | 9.0 | 7.9 | 18.83 |

## Data

- C236: 16 held-out RIRs at 4 microphone positions (sources S1-1, S2-1, S3-1, S5-1, S6-1, S7-1); training pairs {'dechorate': 468, 'VUT_FIT_L207': 7, 'VUT_FIT_L212': 10, 'VUT_FIT_Q301': 1}; BUT pairs dropped in the training rooms: VUT_FIT_L207/M09/S2-1, VUT_FIT_L207/M09/S2-1-T, VUT_FIT_Q301/M14/S1-1-T.
- L212: 10 held-out RIRs at 4 microphone positions (sources S1-1-T, S2-1-T, S4-1, S5-1); training pairs {'dechorate': 468, 'VUT_FIT_C236': 13, 'VUT_FIT_L207': 7, 'VUT_FIT_Q301': 1}; BUT pairs dropped in the training rooms: VUT_FIT_C236/M18/S7-1, VUT_FIT_C236/M19/S2-1, VUT_FIT_C236/M19/S3-1, VUT_FIT_L207/M09/S2-1, VUT_FIT_L207/M09/S2-1-T, VUT_FIT_Q301/M14/S1-1-T.
- Training filter (as E1): BUT pairs dropped for teacher error > 20°: VUT_FIT_C236/M19/S3-1, VUT_FIT_L207/M09/S2-1, VUT_FIT_L207/M09/S2-1-T; T6: VUT_FIT_C236/M18/S7-1, VUT_FIT_C236/M19/S2-1, VUT_FIT_Q301/M14/S1-1-T. The dEchorate part is the 468 filtered HT pairs of stage 3.
- BUT pairs are the stored `but-all` pair files (unchanged `exact` twins; outside T6 their strongest peak is the direct sound, so anchoring at the direct-sound sample gives the same pairs); all BUT ID values are inside the corpus range, so no clamping.

## Runs and commands

- W&B group `id-distill`: e2-C236-D, e2-C236-L, e2-L212-D, e2-L212-L.
- `scripts/id_distill/e2.py data refs queue`; training `train_distill.py --arm {D,L} --pairs <EXP>/e2/<fold>/pairs_train.csv --heldout --allow-s8 --balance group --steps 5000 --ckpt-every 2500 --sigma <EXP>/sigma_HT.pt` (seed 2024).
