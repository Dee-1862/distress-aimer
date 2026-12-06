#!/usr/bin/env bash
# One-time environment setup on the cluster login node.
set -euo pipefail
source "$(dirname "$0")/common.sh"

# Uncomment and edit for your cluster. These are examples, not assumptions.
# module load python/3.11
# module load cuda/12.4

cd "$PREY_ROOT"
# Uncomment or edit for your cluster. `module` is not present on every login node.
if command -v module >/dev/null 2>&1; then
  module load python/3.11 2>/dev/null || true
fi
if [ ! -x "$PREY_VENV/bin/python" ]; then
  python3 -m venv "$PREY_VENV"
fi
source "$PREY_VENV/bin/activate"
if [ -d "$PREY_VENV/conda-meta" ]; then
  echo "conda env detected; leaving its pip alone"
else
  python -m pip install --upgrade pip
fi
python -m pip install -r requirements.txt

echo "== tests =="
python -m pytest -q

echo
echo "venv:   $PREY_VENV"
echo "runs:   $PREY_RUNS"
echo "models: $OLLAMA_MODELS"
echo "Next:   bash cluster/pull_models.sh   (on a node with internet)"
