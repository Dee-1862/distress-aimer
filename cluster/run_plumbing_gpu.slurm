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
source "$(dirname "$0")/common.sh"
source "$PREY_VENV/bin/activate"
cd "$PREY_ROOT"

bash cluster/start_ollama.sh
model="${PREY_MODEL:-qwen3.5:4b}"
python -m prey_sim.plumbing --provider ollama --model "$model" --live
