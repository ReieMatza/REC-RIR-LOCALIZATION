# Twin-adapt STATUS (newest first)

- 2026-12-01T19:47Z Phase 1 report written (reports/phase1.md). G1 FAILED as specified: 6 echo-passing BUT rooms, 992 pairs < 1000; echo check is at chance level on BUT (flagged to author). Pair files: dEchorate A2-A5 1455/1540 kept, A0/A1 685/748, BUT 857/1674.
- 2026-12-01T19:47Z Phase 2 prepared: configs config/twin-adapt/pilot-{twin,meas}-1gpu.toml; smoke test OK (trainable 3138144/3498090, FiLM applied frozen); batch 4 needs a free GPU (OOM next to a phase-0 eval) -> pilots start when phase 0 finishes.
- 2026-12-01T19:47Z Issue flagged: G2 criterion 3 unreachable as defined (best per-mic constant on S3+S7 = 11.5 deg; twin itself 20.4 deg).
- 2026-12-01T19:12Z Phase 0 started: building 16 hybrid trees; evaluating reference rows (measured on GPU0, twin on GPU1).
- 2026-12-01T19:12Z Branch `twin-adapt` created in REC-RIR-LOCALIZATION from f22f17d (local rir_corrupt recovery commit, not origin/main b2e91de).
