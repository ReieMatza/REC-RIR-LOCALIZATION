"""R1: dEchorate controls for the A6 fine-tuning tables (labels + existing prediction CSVs only).

Reuses the functions of /storage/reie/experiments/r1-dechorate-controls/compute_controls.py
(nearest training microphone, held-out-label oracles, room x array training constant) and adds:
  - train_room: for the array holdout, the constant fitted per room configuration on the training array
    (compute_controls falls back to one global training constant there, because the held-out array has no labels);
  - trainsrc_mic: for mic x source folds, the constant fitted per room configuration x held-out microphone on the
    labels of the TRAINING sources (planner correction 2026-12; these RIRs are not in the training set either);
  - a check that the regenerated preds_zero_normal.csv reproduce the zero-shot MAE stored in each fold's summary.json;
  - the recomputation of the "35.4" micsrc reference.
Writes per-fold / pooled CSVs under /storage/reie/experiments/r1-dechorate-controls/round2/ and the tables to stdout
as markdown (--md PATH).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/storage/reie/experiments/r1-dechorate-controls")
import compute_controls as cc  # noqa: E402

OUT = Path("/storage/reie/experiments/r1-dechorate-controls/round2")
TAGS = [
    ("zero", "Before fine-tuning"),
    ("ft", "After fine-tuning"),
    ("shuffle", "After FT, permuted metadata (next group)"),
    ("arrayswap", "After FT, metadata swapped between arrays (A0_Mk <-> A1_M(k+5))"),
    ("nn", "Nearest training microphone"),
    ("train_const", "Constant from training labels (room x array)"),
    ("train_room", "Constant from training labels (room, other array)"),
    ("trainsrc_mic", "Constant from training-source labels (room x mic)"),
    ("oracle_group", "Best constant on held-out labels (room x mic) [oracle]"),
    ("oracle_global", "Best global constant on held-out labels [oracle]"),
]


def point(k, cat, pa, pr):
    gt_a, gt_r = cat[k]["angle_deg"], cat[k]["radius_m"]
    return {"rir_path": cat[k]["rir_path"], "source": k[2], "gt_angle_deg": gt_a, "gt_radius_m": gt_r,
            "pred_angle_deg": pa, "pred_radius_m": pr, "ang_err": abs(pa - gt_a),
            "fold_err": cc.fold_err(pa, gt_a), "rad_err": abs(pr - gt_r)}


def train_room_preds(test_keys, train_keys, cat):
    by_room = defaultdict(list)
    for k in train_keys:
        by_room[k[0]].append(k)
    ca = {r: cc.best_constant(np.array([cat[k]["angle_deg"] for k in ks]), cc.ANG_GRID) for r, ks in by_room.items()}
    cr = {r: cc.best_constant(np.array([cat[k]["radius_m"] for k in ks]), cc.RAD_GRID) for r, ks in by_room.items()}
    return [point(k, cat, ca[k[0]], cr[k[0]]) for k in test_keys]


def trainsrc_mic_preds(test_keys, summary, cat):
    train_srcs = set(summary.get("train_srcs") or [])
    by_rm = defaultdict(list)
    for k in cat:
        if k[2] in train_srcs:
            by_rm[(k[0], k[1])].append(k)
    pts = []
    for k in test_keys:
        ks = by_rm[(k[0], k[1])]
        pa = cc.best_constant(np.array([cat[j]["angle_deg"] for j in ks]), cc.ANG_GRID)
        pr = cc.best_constant(np.array([cat[j]["radius_m"] for j in ks]), cc.RAD_GRID)
        pts.append(point(k, cat, pa, pr))
    return pts


def process(fold_dir, cat):
    summary = json.loads((fold_dir / "summary.json").read_text())
    row = cc.process_fold(fold_dir, cat)
    train_keys, test_keys = cc.train_test_keys(summary, cat)
    extra = {}
    if summary.get("split") == "array":
        extra["train_room"] = train_room_preds(test_keys, train_keys, cat)
    if summary.get("split") == "micsrc":
        extra["trainsrc_mic"] = trainsrc_mic_preds(test_keys, summary, cat)
    sw = OUT / "arrayswap" / fold_dir.parent.name / fold_dir.name / "preds_ft_arrayswap.csv"  # scripts/round2/r1_arrayswap.py
    if sw.exists():
        extra["arrayswap"] = cc.align_model_points(cc.per_rir_from_preds(sw), [cat[k]["rir_path"] for k in test_keys])
    for tag, pts in extra.items():
        for s8tag, wo in (("all", False), ("nos8", True)):
            m = cc.metrics_block(pts, without_s8=wo)
            for met in ("n", "ang", "fold", "rad"):
                row[f"{tag}_{s8tag}_{met}"] = m[met]
    # zero-shot reproducibility: clip-level MAE of preds_zero_normal.csv vs summary.json
    zp = fold_dir / "preds_zero_normal.csv"
    with zp.open() as f:
        rr = list(csv.DictReader(f))
    clip_mae = float(np.mean([abs(float(r["pred_angle_deg"]) - float(r["gt_angle_deg"])) for r in rr]))
    row["zero_clip_ang_csv"] = clip_mae
    row["zero_clip_ang_summary"] = (summary.get("zero_normal") or {}).get("ang_mae")
    row["n_nn_missing"] = None if not row["nn_defined"] else int(row["n_test_rirs"]) - int(row["nn_all_n"])
    row["train_srcs"] = "+".join(summary.get("train_srcs") or [])
    row["test_srcs"] = "+".join(summary.get("test_srcs") or [])
    row["test_mics"] = "+".join(summary.get("test_mics") or [])
    return row


def recompute_354():
    """Reproduce the pooled micsrc 'oracle per-group constant' of train_but_loso.py (clip rows of the 3 folds)."""
    rows = []
    for fd in sorted(Path("/storage/reie/experiments/a6-dechorate-micsrc-s2033").glob("fold_*")):
        with (fd / "preds_normal.csv").open() as f:
            rows += list(csv.DictReader(f))
    gt = np.array([float(r["gt_angle_deg"]) for r in rows])
    grp = np.array([r["group_key"] for r in rows])
    rir = np.array([r["rir_path"] for r in rows])
    err = 0.0
    for g in sorted(set(grp)):
        m = grp == g
        c = cc.best_constant(gt[m], cc.ANG_GRID)
        err += np.abs(gt[m] - c).sum()
    pooled_clip = err / len(gt)
    # per-fold version (one constant per room x mic within each fold), RIR-weighted
    per_fold = []
    for fd in sorted(Path("/storage/reie/experiments/a6-dechorate-micsrc-s2033").glob("fold_*")):
        s = json.loads((fd / "summary.json").read_text())
        per_fold.append(s["ft_normal"]["oracle_group"])
    return {"n_clip_rows": int(len(gt)), "n_unique_rirs": int(len(set(rir))), "n_groups": int(len(set(grp))),
            "pooled_clip_oracle_group": float(pooled_clip), "per_fold_oracle_group": per_fold,
            "per_fold_mean": float(np.mean(per_fold))}


def split_key(r):
    if r["split"] == "micfrac":
        return f"micfrac_{int(round(100 * float(r['train_frac'])))}"
    return r["split"]


def cell(r, tag, s8):
    v = [r.get(f"{tag}_{s8}_{m}") for m in ("ang", "fold", "rad")]
    if v[0] is None:
        return "n/a"
    return f"{v[0]:.1f} / {v[1]:.1f} / {v[2]:.2f}"


def pm(vals, nd):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return f"{np.mean(vals):.{nd}f} ± {sd:.{nd}f}"


def tables(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[split_key(r)].append(r)
    order = ["micfrac_80", "micfrac_60", "micfrac_40", "micfrac_20", "array", "micsrc"]
    lines, pooled_rows = [], []
    for key in order:
        rs = groups[key]
        tags = [t for t in TAGS if any(r.get(f"{t[0]}_all_ang") is not None for r in rs) or t[0] == "nn"]
        for s8, lab in (("all", "all sources"), ("nos8", "without S8")):
            n = [r.get(f"ft_{s8}_n") for r in rs]
            heads = [f"{'hold ' + str(r['hold']) if r['split'] == 'array' else 'draw ' + str(r['draw'])} (n={r.get(f'ft_{s8}_n')})"
                     for r in rs]
            lines.append(f"**{key} — {lab}** (cells: raw angle ° / folded angle ° / distance m; pooled = mean ± std over "
                         f"{len(rs)} {'folds' if key == 'array' else 'draws'})")
            lines.append("")
            lines.append("| Method | " + " | ".join(heads) + " | pooled raw | pooled folded | pooled distance |")
            lines.append("|---|" + "---|" * (len(rs) + 3))
            for tag, name in tags:
                if tag == "nn" and not all(r["nn_defined"] for r in rs):
                    lines.append(f"| {name} | " + " | ".join(["not defined (source unseen)"] * len(rs)) + " | n/a | n/a | n/a |")
                    continue
                cells = [cell(r, tag, s8) for r in rs]
                p = [pm([r.get(f"{tag}_{s8}_{m}") for r in rs], nd) for m, nd in (("ang", 1), ("fold", 1), ("rad", 2))]
                lines.append(f"| {name} | " + " | ".join(cells) + " | " + " | ".join(p) + " |")
                pooled_rows.append({"split": key, "s8": s8, "method": tag,
                                    **{f"{m}_{st}": (float(np.mean(vs)) if st == "mean" else (float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0))
                                       for m in ("ang", "fold", "rad") for st in ("mean", "std")
                                       for vs in [[r[f"{tag}_{s8}_{m}"] for r in rs if r.get(f"{tag}_{s8}_{m}") is not None]] if vs}})
            lines.append("")
    return lines, pooled_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cat = cc.load_catalog()
    rows = [process(fd, cat) for fd in cc.collect_folds()]
    keys = sorted({k for r in rows for k in r})
    with (OUT / "r1_per_fold.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines, pooled = tables(rows)
    pk = sorted({k for r in pooled for k in r})
    with (OUT / "r1_pooled.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pk)
        w.writeheader()
        w.writerows(pooled)
    ref = recompute_354()
    (OUT / "r1_ref354.json").write_text(json.dumps(ref, indent=1))
    checks = [{"fold": r["fold_dir"], "csv": r["zero_clip_ang_csv"], "summary": r["zero_clip_ang_summary"],
               "nn_missing": r["n_nn_missing"]} for r in rows]
    (OUT / "r1_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(ref, indent=1))
    print(json.dumps(checks, indent=1))
    if a.md:
        Path(a.md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
