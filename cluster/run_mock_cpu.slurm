#!/usr/bin/env bash
#SBATCH --job-name=prey-mock
#SBATCH --partition=<PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=cluster/logs/mock-%j.out
#SBATCH --error=cluster/logs/mock-%j.err
#
# CPU-only: the mock experiments need no GPU. Edit the two placeholders above.
set -euo pipefail
source "$(dirname "$0")/common.sh"
source "$PREY_VENV/bin/activate"
cd "$PREY_ROOT"

run="$PREY_RUNS/mock"
python -m prey_sim.experiment --mock --out "$run"
python -m prey_sim.report --run "$run" | tee "$run/report.txt"
python -m prey_sim.showcase \
  --run "$run/turns.jsonl" \
  --out "$run/showcase" \
  --wording meeting/wording.example.json
python -m prey_sim.heldout | tee "$run/heldout.txt"

echo "done: $run"
