#!/usr/bin/env python3
"""QUEUE 18 driver: H0 cache (rest) -> check -> H1 heads in the plan's order (two per GPU pair) -> confirmation -> headroom.md -> QUEUE 19 (resume L-full).
Log: /storage/reie/experiments/embedding/run.log. Each finished head: H1_interim.md + STATUS line + push."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/embedding"), str(REPO / "scripts/distill"), str(REPO / "scripts/id_distill")]
PY = sys.executable
CACHE = Path("/storage/reie/experiments/embedding/cache")
LOGS = CACHE / "logs"
H1 = Path("/storage/reie/experiments/embedding/H1")


def log(m):
    print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)


def env(g):
    from cv_queue import env_for
    return env_for(g)


def par(jobs):
    """jobs: list of (gpu, argv, logfile); run in parallel, return exit codes."""
    ps = [subprocess.Popen([PY, *argv], cwd=REPO, env=env(g), stdout=open(lf, "a"), stderr=subprocess.STDOUT) for g, argv, lf in jobs]
    return [p.wait() for p in ps]


def push(paths, msg):
    from eval_distill import git_push
    git_push(paths, msg)


def status(t):
    from eval_distill import status_line
    status_line(t)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    while any(subprocess.run(["pgrep", "-f", f"cache.py {s}"], capture_output=True).returncode == 0 for s in ("test", "val")):
        time.sleep(60)
    assert (CACHE / "test/x.npy").exists() and (CACHE / "val/x.npy").exists(), "test or validation cache missing"
    for pair in (("train_s11", "train_s12"), ("dech_meas", "dech_twin")):
        todo = [s for s in pair if not (CACHE / s / "x.npy").exists()]
        log(f"cache {todo}")
        par([(g, ["scripts/embedding/cache.py", s], LOGS / f"{s}.log") for g, s in zip((0, 1), todo)])
        for s in pair:
            assert (CACHE / s / "x.npy").exists(), f"cache {s} failed (see {LOGS / s}.log)"
    h0_done = (REPO / "reports/embedding/H0_cache.md").exists() and (CACHE / "check.json").exists()  # restart after a crash: H0 already reported
    if not h0_done:
        par([(0, ["scripts/embedding/cache.py", "check"], LOGS / "check.log")])
    c = json.loads((CACHE / "check.json").read_text())
    info = {s: json.loads((CACHE / s / "info.json").read_text()) for s in ("train_s11", "train_s12", "val", "test", "dech_meas", "dech_twin")}
    size = {s: sum(f.stat().st_size for f in (CACHE / s).glob("*") if f.is_file()) / 2 ** 30 for s in info}
    rows = "\n".join(f"| {s} | {info[s]['n']} | {size[s]:.2f} | {info[s]['seconds'] / 60:.0f} |" for s in info)
    import heads
    (REPO / "reports/embedding").mkdir(exist_ok=True)
    if not h0_done:
      (REPO / "reports/embedding/H0_cache.md").write_text("\n".join([
        "# Embedding headroom test, H0: the feature cache\n", "Locked `best.tar`, eval mode, fp32, `return_embedding=True` → x_CTF [257 × 96], stored in fp16 with the 7 metadata entries and the labels. "
        "Protocols and choices: `scripts/embedding/cache.py` (docstring). Cache: `/storage/reie/experiments/embedding/cache/`.\n",
        "| set | clips | size (GB) | minutes |", "|---|---|---|---|", rows, "", "Times are wall-clock on a shared RTX 6000 Ada (another job on the same GPU for part of the time).\n",
        "## Check\n", heads.check_text(), "", "```json", json.dumps(c, indent=1), "```", ""]))
    ok = c["test"]["pass"] and c["dech_meas"]["pass"]
    if not h0_done:
        status(f"QUEUE 18 H0 cache {'done' if ok else 'BLOCKED'} (reports/embedding/H0_cache.md): {heads.check_text()} Sizes: " + ", ".join(f"{s} {info[s]['n']} clips {size[s]:.1f} GB" for s in info) + ".")
        push([REPO / "reports/embedding/H0_cache.md", REPO / "reports/twin-adapt/STATUS.md"], f"embedding headroom H0: cache {'done' if ok else 'BLOCKED'}")
    if not ok:
        log("cache check failed: BLOCKED, going to QUEUE 19"); resume(); return

    def heads_pair(specs):
        todo = [(v, s) for v, s in specs if not (H1 / f"{v}_s{s}/results.json").exists()]
        codes = par([(g, ["scripts/embedding/heads.py", "train", "--variant", v, "--seed", str(s)], H1.parent / f"logs/h1_{v}_s{s}.log") for g, (v, s) in zip((0, 1), todo)])
        heads.tables()
        R = heads.results()
        for v, s in specs:
            r = R.get((v, s))
            if r is None:
                status(f"QUEUE 18 H1 head {v} seed {s}: BLOCKED (no result; see experiments/embedding/logs/h1_{v}_s{s}.log).")
            else:
                status(f"QUEUE 18 H1 head {v} seed {s} (embedding {r['params_embedding']:,} parameters): selected epoch {r['selected_epoch']}, validation metric {r['val']['metric']:.3f}; test angle {r['test']['angle_mae_deg']:.3f} deg, "
                       f"distance {r['test']['distance_mae_m']:.4f} m, folded {r['test']['folded_angle_deg']:.3f} deg (5 000 standard clips); dEchorate measured raw {r['dech_meas']['pooled']['raw_mae_deg']:.1f} deg, "
                       f"r {r['dech_meas']['pooled']['within_mic_r']:+.2f}; HT twin raw {r['dech_twin']['pooled']['raw_mae_deg']:.1f}; gap {r['gap_raw_meas_minus_twin']['pooled']:+.1f} deg (685 RIRs x 20 clips, SNR 20 dB, seed 42).")
        push([REPO / "reports/embedding/H1_interim.md", REPO / "reports/embedding/H1", REPO / "reports/twin-adapt/STATUS.md"], "embedding headroom H1: " + ", ".join(f"{v} s{s}" for v, s in specs))
        return codes

    (H1.parent / "logs").mkdir(parents=True, exist_ok=True)
    for specs in ([("4a", 2024), ("4b", 2024)], [("4c", 2024), ("3", 2024)], [("2", 2024), ("1", 2024)]):
        log(f"heads {specs}"); heads_pair(specs)
    R = heads.results()
    star = min(("4a", "4b", "4c"), key=lambda v: R[(v, 2024)]["val"]["metric"])
    log(f"confirmation: 4* = {star}"); heads_pair([(star, 2025), ("3", 2025)])
    reading, star, d, D = heads.final()
    R = heads.results()
    status(f"SUMMARY of QUEUE 18 (embedding headroom test; reports/embedding/headroom.md). Reading: {reading}. 4* = {star} (best validation of 4a/4b/4c). Delta = test angle MAE of 3 - 4*: seed 2024 {d[2024]:+.3f}, seed 2025 {d[2025]:+.3f}, mean {D:+.3f} deg. "
           "Test angle / distance per head (5 000 standard clips, validation-selected epoch): " + "; ".join(f"{v} s{s} {r['test']['angle_mae_deg']:.3f} deg / {r['test']['distance_mae_m']:.4f} m" for (v, s), r in sorted(R.items(), key=lambda kv: (kv[0][1], heads.VARIANTS.index(kv[0][0]))))
           + ". dEchorate twin-to-measured gap (measured - twin raw, pooled): " + "; ".join(f"{v} s{s} {r['gap_raw_meas_minus_twin']['pooled']:+.1f} deg" for (v, s), r in sorted(R.items(), key=lambda kv: (kv[0][1], heads.VARIANTS.index(kv[0][0])))) + ". Continuing with QUEUE 19 (resume L-full).")
    q = REPO / "reports/QUEUE.md"
    s = q.read_text().replace("## 18. Embedding headroom test (cache + 6 heads + 2 confirmation runs) — RUNNING (started 2026-12-21)", "## 18. Embedding headroom test (cache + 6 heads + 2 confirmation runs) — DONE (2026-12-21/22; summary in STATUS)")
    q.write_text(s)
    push([REPO / "reports/embedding/headroom.md", REPO / "reports/embedding/H1_interim.md", REPO / "reports/embedding/H1", REPO / "reports/QUEUE.md", REPO / "reports/twin-adapt/STATUS.md"], f"embedding headroom: reading {reading}; QUEUE 18 done")
    resume()


def resume():
    """QUEUE 19: restart the L-full queue (it skips runs with a step-5000 evaluation) and its watchdog."""
    lfd = Path("/storage/reie/experiments/id-distill/lfull/watchdog")
    while subprocess.run(["pgrep", "-f", "pause_finish.sh"], capture_output=True).returncode == 0:
        time.sleep(60)
    q = subprocess.Popen([PY, "scripts/id_distill/lfull.py", "queue"], cwd=REPO, env=dict(os.environ, PYTHONUNBUFFERED="1", E1_GPUS="0 1"), stdout=open(lfd / "chain.log", "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    (lfd / "chain.pid").write_text(str(q.pid))
    subprocess.Popen([PY, "scripts/id_distill/e1_watchdog.py"], cwd=REPO, env=dict(os.environ, PYTHONUNBUFFERED="1", E1_WATCH_ROOT=str(lfd.parent)), stdout=open(lfd / "watchdog.out", "a"),
                     stderr=subprocess.STDOUT, start_new_session=True)
    s = (REPO / "reports/QUEUE.md").read_text().replace("## 16. Stage 9: L-full (18 runs) — PAUSED (2026-12-21; f1 and f2 of seed 2024 trained, being evaluated)", "## 16. Stage 9: L-full (18 runs) — RESUMED (QUEUE 19)")
    (REPO / "reports/QUEUE.md").write_text(s)
    status(f"QUEUE 19 started: L-full queue resumed (pid {q.pid}); it continues from the first run without a step-5000 evaluation.")
    push([REPO / "reports/QUEUE.md", REPO / "reports/twin-adapt/STATUS.md"], "QUEUE 19: L-full resumed")
    log("L-full resumed")


if __name__ == "__main__":
    main()
