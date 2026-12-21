#!/usr/bin/env python3
"""QUEUE 21 driver: G0 (composites, check, sigma) -> wait until the paused L-full runs are evaluated -> smoke tests -> G0.md -> G1 queue (36 runs)
-> distill.md and STATUS summary -> QUEUE 22 (resume L-full). Log: /storage/reie/experiments/embedding/distill/run.log."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/embedding"), str(REPO / "scripts/distill"), str(REPO / "scripts/id_distill")]
PY = sys.executable
D = Path("/storage/reie/experiments/embedding/distill")
LFD = Path("/storage/reie/experiments/id-distill/lfull/watchdog")


def log(m):
    print(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), m, flush=True)


def sh(*cmd):
    return subprocess.run([PY, "scripts/embedding/edistill.py", *cmd], cwd=REPO).returncode


def lfull_busy():
    return any(subprocess.run(["pgrep", "-f", p], capture_output=True).returncode == 0 for p in ("pause_finish2.sh", "import lfull", "--arm Lfull"))


def main():
    from eval_distill import git_push, status_line
    D.mkdir(parents=True, exist_ok=True)
    if not (REPO / "reports/embedding/G0.md").exists() or "Smoke test" not in (REPO / "reports/embedding/G0.md").read_text():
        log("G0 checks"); assert sh("g0") == 0
        G = {v: json.loads((D / f"g0_{n}.json").read_text()) for v, n in (("4c", "C4c"), ("3", "C3"))}
        ok = all(g["synthetic"]["pass"] and g["meas"]["pass"] for g in G.values())
        if ok:
            while lfull_busy():
                time.sleep(60)
            log("smoke tests"); assert sh("smoke") == 0
        nums = "; ".join(f"C-{v}: synthetic {g['synthetic']['live']['angle_mae_deg']:.3f} deg / {g['synthetic']['live']['distance_mae_m']:.4f} m (headroom {g['synthetic']['headroom']['angle_mae_deg']:.3f} / "
                         f"{g['synthetic']['headroom']['distance_mae_m']:.4f}), dEchorate measured raw {g['meas']['raw_live']:.2f} (headroom {g['meas']['raw_headroom']:.2f}), HT twin raw {g['twin']['raw_live']:.2f}; "
                         f"trainable {g['trainable']['n_params']:,} / frozen {g['frozen']['n_params']:,} parameters; sigma_emb median {g['sigma_d']['median']:.3f}" for v, g in G.items())
        status_line(f"QUEUE 21 G0 {'done' if ok else 'BLOCKED (reproduction check failed)'} (reports/embedding/G0.md; composites = locked backbone + headroom head seed 2024): {nums}.")
        git_push([REPO / "reports/embedding/G0.md", REPO / "reports/twin-adapt/STATUS.md"], f"embedding distillation G0: {'done' if ok else 'BLOCKED'}")
        if not ok:
            resume(); return
    while lfull_busy():
        time.sleep(60)
    log("G1 queue"); sh("queue")
    assert sh("final") == 0
    R = json.loads((REPO / "reports/embedding/G1/readings.json").read_text())
    a, b = R["G-A"], R["G-B"]
    per = "; ".join(f"s{s}: mean r C-4c {v['mean_r_C4c']:+.3f} / C-3 {v['mean_r_C3']:+.3f}, units correct {v['correct_C4c']}/{v['correct_C3']}, reversals {v['rev_C4c']}/{v['rev_C3']}" for s, v in a["per_seed"].items())
    status_line(f"SUMMARY of QUEUE 21 (embedding distillation; reports/embedding/distill.md): G-A {a['verdict']} (mean r difference C-4c - C-3 {a['mean_r_difference']:+.3f}, positive in {a['positive_seeds']}/3 seeds; "
                f"units correct {a['units_correct_C4c']}/36 vs {a['units_correct_C3']}/36; reversals {a['reversals_C4c']} vs {a['reversals_C3']}). G-B {b['verdict']} (" + ", ".join(f"{k} {v[0]:.2f}-{v[1]:.2f} deg, limit {b['limits'][k]:.2f}" for k, v in b["range"].items()) +
                f"). Per seed: {per}. Continuing with QUEUE 22 (resume L-full).")
    q = REPO / "reports/QUEUE.md"
    q.write_text(q.read_text().replace("## 21. Distillation with the headroom composites (G0 + 36 runs) — RUNNING (started 2026-12-21)", "## 21. Distillation with the headroom composites (G0 + 36 runs) — DONE (summary in STATUS)"))
    git_push([REPO / "reports/embedding/distill.md", REPO / "reports/embedding/G1_interim.md", REPO / "reports/embedding/G1", REPO / "reports/QUEUE.md", REPO / "reports/twin-adapt/STATUS.md"], f"embedding distillation: G-A {a['verdict']}; QUEUE 21 done")
    resume()


def resume():
    from eval_distill import git_push, status_line
    while lfull_busy():
        time.sleep(60)
    q = subprocess.Popen([PY, "scripts/id_distill/lfull.py", "queue"], cwd=REPO, env=dict(os.environ, PYTHONUNBUFFERED="1", E1_GPUS="0 1"), stdout=open(LFD / "chain.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    (LFD / "chain.pid").write_text(str(q.pid))
    subprocess.Popen([PY, "scripts/id_distill/e1_watchdog.py"], cwd=REPO, env=dict(os.environ, PYTHONUNBUFFERED="1", E1_WATCH_ROOT=str(LFD.parent)), stdout=open(LFD / "watchdog.out", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    qf = REPO / "reports/QUEUE.md"
    qf.write_text(qf.read_text().replace("## 22. Resume L-full\n", "## 22. Resume L-full — RUNNING (resumed by the worker)\n", 1))
    status_line(f"QUEUE 22 started: L-full queue resumed (pid {q.pid}); it continues from the first run without a step-5000 evaluation.")
    git_push([REPO / "reports/QUEUE.md", REPO / "reports/twin-adapt/STATUS.md"], "QUEUE 22: L-full resumed")
    log("L-full resumed")


if __name__ == "__main__":
    main()
