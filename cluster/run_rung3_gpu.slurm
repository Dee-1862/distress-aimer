#!/usr/bin/env bash
#SBATCH --job-name=prey-rung3
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=cluster/logs/rung3-%j.out
#SBATCH --error=cluster/logs/rung3-%j.err
#
# The pre-registered role-play rung on one GPU. Edit the three placeholders.
# `prepare` and `score` both save progress, so a job that hits the time limit can be
# resubmitted and will continue. Do not change the model list between the two stages:
# the pre-registration hashes the settings and refuses a mismatch.
set -euo pipefail
# SLURM runs a copy of this script from its spool directory, so $0 does not point
# into the repo. Submit from the repository root; SLURM_SUBMIT_DIR is that root.
PREY_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
if [ ! -f "$PREY_ROOT/cluster/common.sh" ]; then
  echo "submit from the repository root (cluster/common.sh not found under $PREY_ROOT)" >&2
  exit 1
fi
export PREY_ROOT
source "$PREY_ROOT/cluster/common.sh"
source "$PREY_VENV/bin/activate"
cd "$PREY_ROOT"

bash cluster/start_ollama.sh

users=(ollama:qwen3.5:4b ollama:granite4.2:3b)
# Each stage stops after this many minutes and saves its progress. Resubmit to continue.
# Keep the two caps below the job walltime above.
max_minutes="${PREY_MAX_MINUTES:-180}"
folder="$PREY_RUNS/rung3"

python -m prey_sim.rung3 prepare \
  --dir "$folder" \
  --max-minutes "$max_minutes" \
  --user-backends "${users[@]}"

python -m prey_sim.rung3 score \
  --dir "$folder" \
  --max-minutes "$max_minutes"

echo "done: $folder"
