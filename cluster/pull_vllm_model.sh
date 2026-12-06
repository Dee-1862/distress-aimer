#!/usr/bin/env bash
# Download a model into HF_HOME so the compute job does not need internet.
#
#   bash cluster/pull_vllm_model.sh [model]
set -euo pipefail
source "$(dirname "$0")/common.sh"

model="${1:-$PREY_VLLM_MODEL}"
export HF_HOME="${HF_HOME:-$PREY_RUNS/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME}"
# This is the one step that needs the network.
export HF_HUB_OFFLINE=0
mkdir -p "$HF_HOME" "$HF_HUB_CACHE"

echo "downloading $model to $HF_HOME"
(
  module load python/vllm/0.33.0
  python - <<PY
from huggingface_hub import snapshot_download
print(snapshot_download("${model}"))
PY
)
