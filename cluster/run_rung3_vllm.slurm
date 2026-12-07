#!/usr/bin/env bash
#SBATCH --job-name=prey-rung3-vllm
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=cluster/logs/rung3-vllm-%j.out
#SBATCH --error=cluster/logs/rung3-vllm-%j.err
#
# One vLLM server, one model for user, perceiver and judge. The default is a pilot
# (12/5/8); set PREY_TRAINING, PREY_SELECTION and PREY_HELDOUT for the real rung.
# `prepare` and `score` save progress; resubmit to continue.
set -euo pipefail
PREY_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
if [ ! -f "$PREY_ROOT/cluster/common.sh" ]; then
  echo "submit from the repository root" >&2
  exit 1
fi
export PREY_ROOT
source "$PREY_ROOT/cluster/common.sh"
bash "$PREY_ROOT/cluster/start_vllm.sh"
source "$PREY_VENV/bin/activate"
cd "$PREY_ROOT"

folder="${PREY_RUNG3_DIR:-$PREY_RUNS/rung3_pilot}"
users=("vllm:$PREY_VLLM_SERVED_NAME")
common_args=(
  --dir "$folder"
  --user-backends "${users[@]}"
  --perceiver "${users[0]}"
  --judge "${users[0]}"
  --training "${PREY_TRAINING:-12}"
  --selection "${PREY_SELECTION:-5}"
  --heldout "${PREY_HELDOUT:-8}"
)
if [ "${PREY_NO_BACKOFF:-0}" = "1" ]; then
  common_args+=(--no-backoff)
fi
chunk="${PREY_MAX_MINUTES:-80}"

if [ -f "$folder/SCORED" ]; then
  echo "already scored: $folder"
  exit 0
fi
if [ ! -f "$folder/prereg.json" ]; then
  python -m prey_sim.rung3 prepare "${common_args[@]}" --max-minutes "$chunk"
fi
python -m prey_sim.rung3 score "${common_args[@]}" --max-minutes "$chunk"
