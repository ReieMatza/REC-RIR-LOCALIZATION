#!/usr/bin/env python3
"""Twin-adapt gate G2 on the last P-twin checkpoint (criteria as specified, criterion 3 with the author's
2026-12-01 revision: reference = training-source constant (S0, S1, S2, S6, S8 per room configuration and
microphone), not the oracle constant). Raw angle MAE in the gate = clip-level (as the plan's reference values);
RIR-median values are reported next to it. Writes phase2/g2.json and prints PASS/FAIL. Exit code 0 = pass."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

EXP = Path("/storage/reie/experiments/twin-adapt")


def last_epoch(run: Path) -> int:
    eps = [int(re.search(r"epoch(\d+)", p.name).group(1)) for p in (run / "evals").glob("epoch*")
           if (p / "dechorate_heldout_metrics.json").is_file()]
    return max(eps)


def main():
    s0 = EXP / "pilot-step0/evals"
    tw = EXP / "pilot-twin"
    me = EXP / "pilot-meas"
    et, em = last_epoch(tw), last_epoch(me)
    d = lambda p: json.loads(p.read_text())
    loss0 = d(s0 / "heldout_loss.json")["heldout_twin_loss"]
    loss = d(tw / f"evals/epoch{et}/heldout_loss.json")["heldout_twin_loss"]
    syn0 = d(s0 / "synth_guard_1000.json")["angle_mae_deg"]
    syn = d(tw / f"evals/epoch{et}/synth_guard_1000.json")["angle_mae_deg"]
    ht = d(tw / f"evals/epoch{et}/dechorate_heldout_metrics.json")["heldout_S3_S7"]
    hm = d(me / f"evals/epoch{em}/dechorate_heldout_metrics.json")["heldout_S3_S7"]
    c = {
        "1_heldout_loss_10pct_below_step0": {"value": loss, "step0": loss0, "rel_change": loss / loss0 - 1,
                                             "pass": loss <= 0.9 * loss0},
        "2_synth_guard_within_2deg": {"value": syn, "locked": syn0, "pass": syn <= syn0 + 2},
        "3a_edge_fraction_le_0.35": {"value": ht["edge_fraction"], "pass": ht["edge_fraction"] <= 0.35},
        "3b_raw_below_trainsrc_constant": {"value_clip": ht["raw_mae_deg"], "value_rir_median": ht["raw_mae_deg_rir_median"],
                                           "trainsrc_constant": ht["trainsrc_const_raw_mae_deg"],
                                           "oracle_constant_not_a_gate": ht["const_raw_mae_deg"],
                                           "pass": ht["raw_mae_deg"] < ht["trainsrc_const_raw_mae_deg"]},
        "4_twin_5deg_below_meas": {"twin_clip": ht["raw_mae_deg"], "meas_clip": hm["raw_mae_deg"],
                                   "twin_rir_median": ht["raw_mae_deg_rir_median"], "meas_rir_median": hm["raw_mae_deg_rir_median"],
                                   "pass": ht["raw_mae_deg"] <= hm["raw_mae_deg"] - 5},
    }
    ok = all(v["pass"] for v in c.values())
    out = {"G2_pass": ok, "p_twin_epoch": et, "p_meas_epoch": em, "criteria": c}
    (EXP / "phase2").mkdir(exist_ok=True)
    (EXP / "phase2/g2.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("G2", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
