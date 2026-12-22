#!/bin/bash
# Resumable train.py job for TAU powerslurm (gpu-general-pool is preemptible: PreemptMode=REQUEUE, GraceTime=0).
#
# Submit from the repo root:
#   CONFIG=config/<file>.toml RUN_NAME=<name> [START_CKPT=ckpt/epoch35.tar] sbatch slurm/recrir_train.sbatch
#   2 GPUs (configs named *-2gpu): add --gres=gpu:2 ; a GPU type: --gres=gpu:nvidia_l40s:2 ; longer: --time=5-00:00:00
#
# What happens:
#   * The run folder is $SCRATCH/experiments/$RUN_NAME (RUN_NAME defaults to job<id>, which a requeue keeps).
#   * First start: slurm/cluster_config.py writes <run>/cluster.toml (data paths /storage/reie/data -> scratch,
#     rewritten path lists in <run>/paths/, checks every listed file exists) and records the git commit.
#     A requeued or resubmitted job with the same RUN_NAME reuses that cluster.toml unchanged.
#   * If <run>/ckpt/latest.tar exists, train.py starts with --resume, and START_CKPT is NOT passed
#     (train.py applies --start_ckpt after --resume and would overwrite the resumed weights).
#   * latest.tar is written at every validation epoch, so a preemption loses the work since the last one.
#   * 10 min before the time limit Slurm sends USR1 and the job requeues itself; it then resumes from latest.tar.
#   * W&B: one run per RUN_NAME across restarts (WANDB_RUN_ID, resume=allow). Needs `wandb login` on the cluster,
#     or submit with WANDB_MODE=offline.
#
#SBATCH --job-name=recrir-train
#SBATCH --account=public-blaufer_v2
#SBATCH --partition=gpu-general-pool
#SBATCH --qos=public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH --output=/scratch300/reiematza/logs/%x_%j.out

set -uo pipefail
source "$HOME/.cluster_env.sh"

: "${CONFIG:?set CONFIG=config/<file>.toml}"
ENV="${RECRIR_ENV:-$SCRATCH/envs/recrir}"
DATA="${RECRIR_DATA:-$SCRATCH/data}"
RUN_NAME="${RUN_NAME:-job$SLURM_JOB_ID}"
OUT="$SCRATCH/experiments/$RUN_NAME"
NGPU="${SLURM_GPUS_ON_NODE:-1}"
REPO="$SLURM_SUBMIT_DIR"
[ -f "$REPO/train.py" ] || { echo "Submit from the REC-RIR-LOCALIZATION repo root (got $REPO)"; exit 1; }
cd "$REPO"
export PATH="$ENV/bin:$PATH"
mkdir -p "$OUT"

COMMIT="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . ':!reports' || echo -dirty)"
echo "=== $(date '+%F %T') job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) gpus=$NGPU run=$RUN_NAME commit=$COMMIT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# First start of this run: cluster config + record what it was started from.
if [ ! -f "$OUT/cluster.toml" ]; then
    python slurm/cluster_config.py --config "$CONFIG" --out "$OUT" --data "$DATA" || exit 1
    printf 'config=%s\ncommit=%s\nstart_ckpt=%s\nfirst_job=%s\nstarted=%s\n' \
        "$CONFIG" "$COMMIT" "${START_CKPT:-}" "$SLURM_JOB_ID" "$(date '+%F %T')" > "$OUT/cluster_run_info.txt"
else
    FIRST_COMMIT=$(sed -n 's/^commit=//p' "$OUT/cluster_run_info.txt" 2>/dev/null)
    [ "$FIRST_COMMIT" = "$COMMIT" ] || echo "WARNING: run started at commit $FIRST_COMMIT, code is now $COMMIT"
fi

ARGS=(-c "$OUT/cluster.toml" -p "$OUT")
if [ -f "$OUT/ckpt/latest.tar" ]; then
    ARGS+=(-r)
    echo "resuming from $OUT/ckpt/latest.tar"
elif [ -n "${START_CKPT:-}" ]; then
    ARGS+=(-s "$START_CKPT")
    echo "starting from $START_CKPT"
else
    echo "starting from scratch"
fi

export WANDB_RUN_ID="recrir-$(printf '%s' "$RUN_NAME" | tr -c 'A-Za-z0-9_-' '-')"
export WANDB_RESUME=allow
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / NGPU ))

# Requeue ourselves shortly before the time limit (the trainer resumes from latest.tar).
trap 'echo "=== $(date "+%F %T") time limit near: requeueing"; scontrol requeue "$SLURM_JOB_ID"' USR1

torchrun --standalone --nnodes=1 --nproc_per_node="$NGPU" train.py "${ARGS[@]}" &
PID=$!
while true; do
    wait "$PID"; RC=$?
    kill -0 "$PID" 2>/dev/null || break   # wait returns early when the USR1 trap runs; keep waiting
done
echo "=== $(date '+%F %T') train.py exited rc=$RC"
exit $RC
