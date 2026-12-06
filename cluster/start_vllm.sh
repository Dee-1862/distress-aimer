#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server on this node.
#
#   module load python/vllm/0.33.0   (done below, inside a subshell)
#   PREY_VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct
#   PREY_VLLM_SERVED_NAME=prey-user
#
# The project environment stays on Python 3.11; only the server runs in the module.
set -euo pipefail
source "$(dirname "$0")/common.sh"

url="$PREY_VLLM_URL"
log="$PREY_RUNS/vllm-${SLURM_JOB_ID:-local}.log"
export HF_HOME="${HF_HOME:-$PREY_RUNS/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME}"
# The weights should already be pulled; do not let a compute node wait on the network.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$PREY_RUNS" "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE"

if curl -fsS "$url/models" >/dev/null 2>&1; then
  echo "vllm already up at $url"
  exit 0
fi

echo "starting vllm with $PREY_VLLM_MODEL as $PREY_VLLM_SERVED_NAME"
(
  module load python/vllm/0.33.0
  if command -v vllm >/dev/null 2>&1; then
    exec vllm serve "$PREY_VLLM_MODEL" \
      --served-model-name "$PREY_VLLM_SERVED_NAME" \
      --host 127.0.0.1 \
      --port 8000 \
      --dtype bfloat16 \
      --max-model-len 8192 \
      --gpu-memory-utilization 0.90 \
      --generation-config vllm
  fi
  # Fallback for a module that exposes the package but not the console script.
  exec python -m vllm.entrypoints.openai.api_server \
    --model "$PREY_VLLM_MODEL" \
    --served-model-name "$PREY_VLLM_SERVED_NAME" \
    --host 127.0.0.1 \
    --port 8000 \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.90 \
    --generation-config vllm
) > "$log" 2>&1 &

for _ in $(seq 1 90); do
  if curl -fsS "$url/models" >/dev/null 2>&1; then
    echo "vllm up; log $log"
    exit 0
  fi
  sleep 10
done

echo "vllm did not start within 15 minutes; last lines of $log:" >&2
tail -40 "$log" >&2 || true
exit 1
