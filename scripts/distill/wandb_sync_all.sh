#!/usr/bin/env bash
# Mirror the distillation runs into W&B (project rec-rir-localization): back-fill the finished pilot arms, then
# follow D-big and L-big live until their training and evaluations are done. CPU only; training is not touched.
# Usage (repo root): nohup bash scripts/distill/wandb_sync_all.sh > /storage/reie/experiments/distill-big/wandb_sync.log 2>&1 &
set -u
REPO=/storage/reie/REC-RIR-LOCALIZATION
PY=/storage/reie/.venv_custom_ssh/bin/python
P=/storage/reie/experiments/distill
B=/storage/reie/experiments/distill-big
cd $REPO
# key from line 1 of the key file; never echoed
export WANDB_API_KEY="$(grep -m1 '^WANDB_API_KEY=' /storage/reie/.WANDB_KEY | cut -d= -f2- | tr -d '\r\n "'"'"' ')"
export WANDB_SILENT=true
S="$PY scripts/distill/wandb_sync.py"
$S --run $B/D --name distill-big-D --group distill-big --step0 $B/step0/results.json --follow \
   --tags distill distill-big arm-D dechorate twin-teacher kl-G1 \
   --notes "D-big: KL (G1 only) + emb + trunk vs the locked model on the twin; groups G1/G2/G3 balanced; 7500 steps. Plan: reports/distill-big/EXPERIMENTS_DISTILL_BIG.md" &
$S --run $B/L --name distill-big-L --group distill-big --step0 $B/step0/results.json --follow \
   --tags distill distill-big arm-L dechorate true-labels \
   --notes "L-big: true labels on all groups (G1/G2/G3 balanced); 7500 steps. Plan: reports/distill-big/EXPERIMENTS_DISTILL_BIG.md" &
# back-fill the finished pilot (D was uploaded first, as the test; its state file makes a re-run a no-op apart from the artifact)
[ -f $P/L/wandb_sync_state.json ] || $S --run $P/L --name distill-pilot-L --group distill-pilot --step0 $P/step0/results.json \
   --tags distill pilot arm-L dechorate true-labels --notes "Distillation pilot arm L (true labels), 20000 steps. Report: reports/distill/report.md"
[ -f $P/Dfilm/wandb_sync_state.json ] || $S --run $P/Dfilm --name distill-pilot-Dfilm --group distill-pilot --step0 $P/step0/results.json \
   --tags distill pilot arm-Dfilm cancelled --notes "Pilot arm D-film, cancelled by the planner at about step 2150 (before its first checkpoint)."
wait
