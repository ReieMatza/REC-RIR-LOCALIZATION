#!/usr/bin/env python3
"""Distill-CV unit table and pooled analysis (EXPERIMENTS_DISTILL_CV.md section 5).

Unit = one fold x one array (A0, A1): 12 units. Per unit and arm at the judged step (5000): unit_correct (more than
half of the microphone positions order the two held-out sources correctly), within-microphone r, raw error, and the
training-source constant's raw error on the same RIRs. References: the locked model (step 0) and the teacher on
the twin (ceiling; defines the teacher-reliable units).

Fixed in advance:
- an arm generalizes if unit-correct in >= 9 of 12 units and its mean within-microphone r over the 12 is >= 0.4;
- X better than Y if X's r is higher in >= 9 of 12 units and the mean difference is >= 0.2 (D vs L, DL vs L, DL vs D,
  both directions);
- the same on the teacher-reliable units only (secondary); two-sided sign test p-values (descriptive).

Commands:  update   rebuild the table from the available results, write reports/distill-cv/interim.md and
                    unit_table.csv, log the tables to the W&B run `cv-summary` (group distill-cv)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_data import EXP, FOLDS_JSON, load_folds  # noqa: E402
from common import PROJECT  # noqa: E402

REPORT = PROJECT / "reports/distill-cv"
ARMS = ("D", "L", "DL")
JUDGED = 5000
COMPARISONS = (("D", "L"), ("DL", "L"), ("DL", "D"))


def _res(k, arm, step):
    p = (EXP / f"f{k}" / "step0" / "results.json") if arm == "locked" else (EXP / f"f{k}" / arm / "evals" / f"step{step}" / "results.json")
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if "synth_1000" in r else None


def unit_table(step=JUDGED) -> pd.DataFrame:
    rows = []
    for f in load_folds():
        k = f["fold"]
        r0 = _res(k, "locked", 0)
        for arr in ("A0", "A1"):
            row = {"fold": k, "heldout": "+".join(f["heldout"]), "array": arr, "unit": f"f{k}-{arr}"}
            if r0 is not None:
                row.update(locked_correct=r0["heldout"][arr]["unit_correct"], locked_r=r0["heldout"][arr]["within_mic_r"],
                           locked_raw=r0["heldout"][arr]["raw_mae_deg"],
                           teacher_correct=r0["teacher_twin"][arr]["unit_correct"],
                           teacher_r=r0["teacher_twin"][arr]["within_mic_r"],
                           teacher_order=r0["teacher_twin"][arr]["pair_order_acc"],
                           const_raw=r0["trainsrc_const"][arr]["raw_mae_deg"])
            for arm in ARMS:
                r = _res(k, arm, step)
                if r is None:
                    continue
                h = r["heldout"][arr]
                row.update({f"{arm}_correct": h["unit_correct"], f"{arm}_order": h["pair_order_acc"],
                            f"{arm}_r": h["within_mic_r"], f"{arm}_raw": h["raw_mae_deg"],
                            f"{arm}_swap_raw": r["arrayswap"][arr]["raw_mae_deg"],
                            f"{arm}_memo_raw": r["train_memo"][arr]["raw_mae_deg"],
                            f"{arm}_synth": r["synth_1000"]["angle_mae_deg"]})
            rows.append(row)
    return pd.DataFrame(rows)


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return float("nan")
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def analysis(t: pd.DataFrame, subset_name="all") -> dict:
    out = {"subset": subset_name, "n_units": int(len(t)), "arms": {}, "comparisons": {}}
    for arm in ARMS:
        if f"{arm}_r" not in t or t[f"{arm}_r"].isna().any():
            out["arms"][arm] = {"complete": False, "n_units_done": int(t.get(f"{arm}_r", pd.Series(dtype=float)).notna().sum())}
            continue
        nc = int(t[f"{arm}_correct"].astype(bool).sum())
        mr = float(t[f"{arm}_r"].mean())
        need = math.ceil(0.75 * len(t))  # 9 of 12 on all units
        out["arms"][arm] = {"complete": True, "units_correct": nc, "mean_within_mic_r": mr,
                            "mean_raw": float(t[f"{arm}_raw"].mean()), "mean_const_raw": float(t.const_raw.mean()),
                            "generalizes": bool(nc >= need and mr >= 0.4), "needed_correct": need}
    for x, y in COMPARISONS:
        for a_, b_ in ((x, y), (y, x)):
            if not (out["arms"].get(a_, {}).get("complete") and out["arms"].get(b_, {}).get("complete")):
                continue
            d = t[f"{a_}_r"] - t[f"{b_}_r"]
            wins, losses = int((d > 0).sum()), int((d < 0).sum())
            need = math.ceil(0.75 * len(t))
            out["comparisons"][f"{a_} > {b_}"] = {"units_higher_r": wins, "units_lower_r": losses,
                                                  "mean_r_difference": float(d.mean()), "needed_units": need,
                                                  "better": bool(wins >= need and d.mean() >= 0.2),
                                                  "sign_test_p_two_sided_descriptive": sign_test(wins, losses)}
    return out


def fmt_table(t: pd.DataFrame) -> str:
    cols = ["unit", "heldout", "teacher_correct", "teacher_r", "locked_correct", "locked_r", "const_raw"]
    for arm in ARMS:
        cols += [f"{arm}_correct", f"{arm}_order", f"{arm}_r", f"{arm}_raw", f"{arm}_memo_raw"]
    cols = [c for c in cols if c in t]

    def cell(v):
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return "–" if math.isnan(v) else f"{v:.2f}" if abs(v) < 2 else f"{v:.1f}"
        return "–" if v is None else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(cell(r[c]) if c in r and not (isinstance(r[c], float) and pd.isna(r[c])) else "–" for c in cols) + " |")
    return "\n".join(lines)


def update(log_wandb=True):
    t = unit_table(JUDGED)
    t2500 = unit_table(2500)
    REPORT.mkdir(parents=True, exist_ok=True)
    t.to_csv(REPORT / "unit_table.csv", index=False)
    a_all = analysis(t, "all units")
    rel = t[t.get("teacher_correct", pd.Series(False, index=t.index)).fillna(False).astype(bool)] if "teacher_correct" in t else t.iloc[0:0]
    a_rel = analysis(rel, "teacher-reliable units (secondary)")
    (REPORT / "analysis.json").write_text(json.dumps({"judged_step": JUDGED, "all": a_all, "teacher_reliable": a_rel}, indent=1))
    done = {arm: int(t[f"{arm}_r"].notna().sum()) if f"{arm}_r" in t else 0 for arm in ARMS}
    fj = json.loads(FOLDS_JSON.read_text())
    lines = ["# Distill-CV: interim unit table", "",
             f"Written by the worker; regenerated by `scripts/distill/cv_tables.py update` after every finished run. "
             f"Units done at step {JUDGED}: " + ", ".join(f"{a} {n}/12" for a, n in done.items()) + ".", "",
             "Folds (held-out pairs): " + "; ".join(f"f{f['fold']} {'+'.join(f['heldout'])}" for f in fj["folds"]) + ".", "",
             f"## Units at step {JUDGED} (judged)", "",
             "correct = more than half of the microphone positions order the two held-out sources correctly; r = within-microphone r "
             "(per-RIR medians); raw = held-out raw MAE (°); const_raw = training-source constant per position on the same RIRs; "
             "memo_raw = raw MAE on the fold's training sources (5 clips per RIR); teacher = locked model on the twin (ceiling); "
             "locked = locked model on the measured RIRs.", "", fmt_table(t), "",
             f"## Units at step 2500 (monitoring only)", "", fmt_table(t2500), "",
             "## Pooled analysis so far (section 5; final only when all arms have 12 units)", "",
             "```json", json.dumps({"all": a_all, "teacher_reliable": a_rel}, indent=1), "```", ""]
    (REPORT / "interim.md").write_text("\n".join(lines))
    if log_wandb:
        try:
            import wandb
            wb = wandb.init(project="rec-rir-localization", id="cv-summary", name="cv-summary", group="distill-cv",
                            job_type="analysis", resume="allow", dir=str(EXP))
            wb.log({"units_step5000": wandb.Table(dataframe=t.astype(object).where(t.notna(), None)),
                    "units_step2500": wandb.Table(dataframe=t2500.astype(object).where(t2500.notna(), None)),
                    **{f"done/{a}": n for a, n in done.items()}})
            for sub, an in (("all", a_all), ("teacher_reliable", a_rel)):
                for arm, v in an["arms"].items():
                    for kk, vv in v.items():
                        wb.summary[f"{sub}/{arm}/{kk}"] = vv
                for c, v in an["comparisons"].items():
                    for kk, vv in v.items():
                        wb.summary[f"{sub}/{c}/{kk}"] = vv
            wb.finish()
        except Exception as e:  # W&B down: keep the local files; back-fill later
            print(f"W&B logging failed: {e!r}", flush=True)
    return t, a_all, a_rel


if __name__ == "__main__":
    {"update": update}[sys.argv[1]]()
