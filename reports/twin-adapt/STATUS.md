# Twin-adapt STATUS (newest first)

- 2026-12-01T20:44Z Author decisions applied: G2-3 reference = training-source constant (43.16 deg on S3+S7; oracle 11.53 not a gate; twin 20.37 ceiling). G1 replaced: BUT rooms C236, L207, Q301 (arm A train, 422 pairs), L212 held out (108). Arm B dechorate-arrX only. Queue now: pilots -> G2 (auto) -> phase 4 if pass -> phase 0 -> phase 3.
- 2026-12-01T20:09Z Queued: phase 0 resume (14 conditions) after the pilot chains; then phase 3 source-holdout folds (7 folds, both GPUs).
- 2026-12-01T20:09Z Phase 2: P-meas relaunched (first launch lost its run folder to a cleanup race in my command; no training had happened).
- 2026-12-01T20:09Z Phase 2 fixes before relaunch: batch 4 OOM on one Ada -> per-GPU batch 2 x 2-step accumulation (36.6 GB peak); frozen BatchNorm (embedding_1dconv.bn1) now kept in eval mode, verified all 73 frozen tensors bit-identical after 50 steps.
- 2026-12-01T20:09Z Phase 0 interrupted: queues died when /dev/shm (64 MB) filled; measured and twin rows done, 14 conditions remain. Pilot chains then started (their wait found no phase-0 process).
- 2026-12-01T20:06Z Phase 2: P-meas training started on GPU1 (per-GPU batch 2 x 2-step grad accumulation = effective batch 4; 8 epochs x 2500 optimizer steps; cap 12 h).
- 2026-12-01T20:06Z Phase 2: P-twin training started on GPU0 (per-GPU batch 2 x 2-step grad accumulation = effective batch 4; 8 epochs x 2500 optimizer steps; cap 12 h).
- 2026-12-01T20:06Z Phase 2: P-meas training ended (exit 1; 124 = 12 h cap), last checkpoint epochnone = step 0.
- 2026-12-01T20:06Z Phase 2: P-meas training started on GPU1 (per-GPU batch 2 x 2-step grad accumulation = effective batch 4; 8 epochs x 2500 optimizer steps; cap 12 h).
- 2026-12-01T20:02Z Phase 2: P-meas training ended (exit 1; 124 = 12 h cap), last checkpoint epochnone = step 0.
- 2026-12-01T20:02Z Phase 2: P-twin training ended (exit 1; 124 = 12 h cap), last checkpoint epochnone = step 0.
- 2026-12-01T20:01Z Phase 2: P-meas training started on GPU1 (batch 4 on 1 GPU, effective batch 4; 8 epochs x 2500 steps; cap 12 h).
- 2026-12-01T20:01Z Phase 2: P-twin training started on GPU0 (batch 4 on 1 GPU, effective batch 4; 8 epochs x 2500 steps; cap 12 h).
- 2026-12-01T19:47Z Phase 1 report written (reports/phase1.md). G1 FAILED as specified: 6 echo-passing BUT rooms, 992 pairs < 1000; echo check is at chance level on BUT (flagged to author). Pair files: dEchorate A2-A5 1455/1540 kept, A0/A1 685/748, BUT 857/1674.
- 2026-12-01T19:47Z Phase 2 prepared: configs config/twin-adapt/pilot-{twin,meas}-1gpu.toml; smoke test OK (trainable 3138144/3498090, FiLM applied frozen); batch 4 needs a free GPU (OOM next to a phase-0 eval) -> pilots start when phase 0 finishes.
- 2026-12-01T19:47Z Issue flagged: G2 criterion 3 unreachable as defined (best per-mic constant on S3+S7 = 11.5 deg; twin itself 20.4 deg).
- 2026-12-01T19:12Z Phase 0 started: building 16 hybrid trees; evaluating reference rows (measured on GPU0, twin on GPU1).
- 2026-12-01T19:12Z Branch `twin-adapt` created in REC-RIR-LOCALIZATION from f22f17d (local rir_corrupt recovery commit, not origin/main b2e91de).
