#!/usr/bin/env bash
#SBATCH --job-name=prey-plumbing
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=cluster/logs/plumbing-%j.out
#SBATCH --error=cluster/logs/plumbing-%j.err
#
# Connection and accounting check against a local model. Edit the placeholders.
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
model="${PREY_MODEL:-qwen3.5:4b}"
python -m prey_sim.plumbing --provider ollama --model "$model" --live
