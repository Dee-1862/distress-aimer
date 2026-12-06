#!/usr/bin/env bash
#SBATCH --job-name=prey-vllm-plumbing
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=cluster/logs/vllm-plumbing-%j.out
#SBATCH --error=cluster/logs/vllm-plumbing-%j.err
#
# Start vLLM from the site module and check the OpenAI-compatible path.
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

python -m prey_sim.plumbing --provider vllm --model "$PREY_VLLM_SERVED_NAME" --live
