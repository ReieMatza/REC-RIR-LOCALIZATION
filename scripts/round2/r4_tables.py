"""R4: markdown tables, round-1 value next to the standard-protocol value (reads existing JSON only)."""
import json
import re
from pathlib import Path

E = Path("/storage/reie/experiments")
R4 = E / "r4-unified-protocol"
L = E / "free-mic-z-h100-miczfree-s2033"


def J(p):
    return json.loads(Path(p).read_text())


def a1_txt(p):
    """Parse 'full test: angle MAE=…°  distance MAE=… m … seed=…' from an a1_summary.txt."""
    t = Path(p).read_text()
    m = re.search(r"full test: angle MAE=([\d.]+)°\s+distance MAE=([\d.]+) m\s+n=(\d+).*?seed=(\d+)", t)
    return float(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4))


def d(new, old, nd):
    return f"{new - old:+.{nd}f}"


out = []
P = out.append

# ---- 1. headline / A8 / seed 2025 -------------------------------------------------------------
P("### 1. Headline, second seed, A8 (full test, n = 5000, SNR U[5, 20] dB)")
P("")
P("Round 1: old lists (`reie_validation_speech_quick` / `reie_train_noise`). R4: C2 held-out lists. Same 5000 RIRs.")
P("")
P("| Model (checkpoint) | clip seed | Round 1 angle ° | R4 angle ° | Δ | Round 1 distance m | R4 distance m | Δ |")
P("|---|---|---|---|---|---|---|---|")
rows = [
    ("Locked, seed 2024 (`free-mic-z-h100-miczfree-s2033/ckpt/best.tar`, ep 40)",
     a1_txt(L / "a1_eval/a1_summary.txt"), (J(R4 / "a3/a3_summary.json")["input_ablations"]["normal"], None)),
    ("Second seed 2025 (`…-seed2025/ckpt/best.tar`, ep 46)",
     a1_txt(E / "free-mic-z-h100-miczfree-s2033-seed2025/a1_eval/a1_summary.txt"),
     a1_txt(R4 / "seed2025-normal/a1_summary.txt")),
    ("A8 from scratch, localization losses only (`a8-…/ckpt/best.tar`, ep 57)",
     a1_txt(E / "a8-no-rir-reconstruction-miczfree-s2033/a8_test_eval/a1_summary.txt"),
     a1_txt(R4 / "a8/a1_summary.txt")),
]
for name, old, new in rows:
    if isinstance(new, tuple) and isinstance(new[0], dict):
        a4b = J(R4 / "a4/a4_summary_r4_c2.json")["baseline"]  # unrounded locked baseline on the same clips
        na, nr, ns = a4b["angle_mae_deg"], a4b["distance_mae_m"], 2024
    else:
        na, nr, _, ns = new
    P(f"| {name} | {ns} | {old[0]:.3f} | {na:.3f} | {d(na, old[0], 3)} | {old[1]:.4f} | {nr:.4f} | {d(nr, old[1], 4)} |")
P("| Chance (training-mean constants on test labels) | — | 44.753 | 44.753 | 0 | 1.9872 | 1.9872 | 0 |")
P("")

# ---- 2. A3 ------------------------------------------------------------------------------------
r1 = J(L / "a3_eval/a3_summary.json")
r4 = J(R4 / "a3/a3_summary.json")
r1m = J(L / "a3_eval/a3_metadata_only_fixed1024.json")
P("### 2. A3 input ablations and single-input networks")
P("")
P("Round 1: fixed 1024-clip subset at 20 dB, old lists. R4: full test, n = 5000, SNR U[5, 20], C2 lists, "
  "permute/noise seed 2024. R4 input-ablation values were recorded to 2 decimals (from the run log).")
P("")
P("| Row | Round 1 angle ° | R4 angle ° | Round 1 distance m | R4 distance m |")
P("|---|---|---|---|---|")
names = {"normal": "Normal", "meta_zero": "Metadata zeroed", "meta_permute": "Metadata permuted",
         "audio_silence": "Audio → silence", "audio_noise": "Audio → noise", "audio_permute": "Audio permuted"}
for k, nm in names.items():
    o, n = r1["input_ablations"][k], r4["input_ablations"][k]
    P(f"| {nm} | {o['angle_mae_deg']:.2f} | {n['angle_mae_deg']:.2f} | {o['distance_mae_m']:.3f} | {n['distance_mae_m']:.3f} |")
o, n = r1["audio_only"], r4["audio_only"]
P(f"| Audio-only network (ep {n['checkpoint_epoch']}), raw | {o['angle_mae_deg']:.2f} | {n['angle_mae_deg']:.2f} | "
  f"{o['distance_mae_m']:.3f} | {n['distance_mae_m']:.3f} |")
P(f"| Audio-only network, mirror-folded angle | {o['mirror_folded_angle_mae_deg']:.2f} | "
  f"{n['mirror_folded_angle_mae_deg']:.2f} | — | — |")
n = r4["metadata_only"]
P(f"| Metadata-only MLP (ep {n['checkpoint_epoch']}; no audio, so speech/noise lists do not matter) | "
  f"{r1m['angle_mae_deg']:.2f} | {n['angle_mae_deg']:.2f} | {r1m['distance_mae_m']:.3f} | {n['distance_mae_m']:.3f} |")
P("")

# ---- 3. A4 ------------------------------------------------------------------------------------
n4 = J(R4 / "a4/a4_summary_r4_c2.json")
o_noise = {g["group"]: g for f in ("a4_summary_noise0.json", "a4_summary_noise1.json")
           for g in J(L / "a4_eval" / f)["noise"]}
o_mir = J(L / "a4_eval/a4_summary_mirror.json")
P("### 3. A4 remaining pieces (locked model)")
P("")
P(f"Round 1: fixed 1024 @ 20 dB (baseline {o_mir['baseline']['angle_mae_deg']:.2f}° / "
  f"{o_mir['baseline']['distance_mae_m']:.3f} m). R4: full test n = 5000, SNR U[5, 20], C2 lists (baseline "
  f"{n4['baseline']['angle_mae_deg']:.2f}° / {n4['baseline']['distance_mae_m']:.3f} m). Ten noise seeds (42–51) each.")
P("")
P("**Noise perturbation** (each entry of the group × U[0.9, 1.1]); Δ against the baseline, mean ± std over seeds:")
P("")
P("| Group | Round 1 Δangle ° | R4 Δangle ° | Round 1 Δdistance m | R4 Δdistance m |")
P("|---|---|---|---|---|")
for g in n4["noise"]:
    o = o_noise[g["group"]]
    P(f"| {g['group']} | {o['angle_delta_mean']:+.2f} ± {o['angle_delta_std']:.2f} | "
      f"{g['angle_delta_mean']:+.2f} ± {g['angle_delta_std']:.2f} | {o['distance_delta_mean']:+.3f} ± "
      f"{o['distance_delta_std']:.3f} | {g['distance_delta_mean']:+.3f} ± {g['distance_delta_std']:.3f} |")
P("")
om, nm_ = o_mir["mirror_test"], n4["mirror_test"]
P("**Mirror test** (x_m ← 1 − x_m; target 180° − θ̂ of the unmirrored prediction):")
P("")
P("| Quantity | Round 1 | R4 |")
P("|---|---|---|")
for key, lab, fmt in [("frac_within_5deg", "Fraction within 5° of 180° − θ̂", "{:.3f}"),
                      ("frac_within_1deg", "Fraction within 1°", "{:.3f}"),
                      ("flip_exact_fraction", "Fraction exactly 180° − θ̂", "{:.3f}"),
                      ("median_abs_pred_vs_180_minus_old", "Median \\|θ̂_mirror − (180° − θ̂)\\| °", "{:.1f}"),
                      ("mean_abs_pred_vs_180_minus_old", "Mean \\|θ̂_mirror − (180° − θ̂)\\| °", "{:.2f}"),
                      ("median_abs_distance_change_m", "Median \\|Δ distance\\| m", "{:.3f}"),
                      ("mean_abs_distance_change_m", "Mean \\|Δ distance\\| m", "{:.3f}"),
                      ("mirrored_angle_mae_deg", "Angle MAE against the true θ after mirroring °", "{:.2f}")]:
    P(f"| {lab} | {fmt.format(om[key])} | {fmt.format(nm_[key])} |")
P("")
P("**Angle MAE by \\|x_m/L_x − 0.5\\|** (five equal-width bins):")
P("")
P("| Bin | Round 1 n | Round 1 angle ° | R4 n | R4 angle ° |")
P("|---|---|---|---|---|")
for bo, bn in zip(o_mir["angle_bins_by_abs_mic_x"]["bins"], n4["angle_bins_by_abs_mic_x"]["bins"]):
    P(f"| [{bn['abs_mic_x_minus_half_lo']:.1f}, {bn['abs_mic_x_minus_half_hi']:.1f}) | {bo['n']} | "
      f"{bo['angle_mae_deg']:.2f} | {bn['n']} | {bn['angle_mae_deg']:.2f} |")
P("")

# ---- 4. A5 ------------------------------------------------------------------------------------
n5 = J(R4 / "a5/a5_summary_r4_c2.json")
o5a = J(L / "a5_eval/a5_summary_snr5_15.json")
o5b = J(L / "a5_eval/a5_summary_snr10_20.json")
s5 = J(R4 / "a5-seed2025/a5_summary_r4_c2_s2025.json")
o_snr = {**o5a["by_snr"], **o5b["by_snr"]}
P("### 4. A5 breakdowns (one clip per test RIR, fixed SNR per pass)")
P("")
P("Round 1: old lists, seed 2024 (5/15 dB and 10/20 dB in two runs). R4: C2 lists, seed 2024; seed 2025 model with "
  f"its own clip seed {s5['seed']}. No round-1 SNR row exists for seed 2025.")
P("")
P("| SNR | Round 1 angle ° | R4 angle ° | Round 1 distance m | R4 distance m | Seed 2025 R4 angle ° | Seed 2025 R4 distance m |")
P("|---|---|---|---|---|---|---|")
for s in ("5", "10", "15", "20"):
    o, n, q = o_snr[s], n5["by_snr"][s], s5["by_snr"][s]
    P(f"| {s} dB | {o['angle_mae_deg']:.2f} | {n['angle_mae_deg']:.2f} | {o['distance_mae_m']:.3f} | "
      f"{n['distance_mae_m']:.3f} | {q['angle_mae_deg']:.2f} | {q['distance_mae_m']:.3f} |")
P("")
P("Bins at 20 dB, round-1 edges (quantile bins; true angle in equal 36° bins). Cells: angle ° / distance m.")
P("")
labels = {"by_RT60": "RT60 (s)", "by_room_size_sqrt_LW": "√(L·W) (m)", "by_true_angle_deg": "True angle (°)",
          "by_true_distance_m": "True distance (m)"}
for key, lab in labels.items():
    P(f"| {lab} bin | Round 1 n | Round 1 | R4 n | R4 |")
    P("|---|---|---|---|---|")
    for bo, bn in zip(o5b["breakdowns_at_focus_snr"][key], n5["breakdowns_at_focus_snr"][key]):
        P(f"| [{bn['lo']:.3g}, {bn['hi']:.3g}] | {bo['n']} | {bo['angle_mae_deg']:.2f} / {bo['distance_mae_m']:.3f} | "
          f"{bn['n']} | {bn['angle_mae_deg']:.2f} / {bn['distance_mae_m']:.3f} |")
    P("")

print("\n".join(out))
