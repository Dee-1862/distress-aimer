#!/usr/bin/env bash
# Pull the local models into OLLAMA_MODELS. Needs outbound internet.
# Run this on a node that has it, before submitting the GPU job.
set -euo pipefail
source "$(dirname "$0")/common.sh"

models=("$@")
if [ ${#models[@]} -eq 0 ]; then
  models=(qwen3.5:4b granite4.2:3b)
fi

bash "$(dirname "$0")/start_ollama.sh"
for model in "${models[@]}"; do
  echo "== pull $model =="
  ollama pull "$model"
done
curl -fsS "$PREY_OLLAMA_URL/api/tags" | python3 -c "import json,sys; print('\n'.join(m['name'] for m in json.load(sys.stdin)['models']))"
