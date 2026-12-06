#!/usr/bin/env bash
# Start an Ollama server on this node, with its model cache on scratch.
set -euo pipefail
source "$(dirname "$0")/common.sh"

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is not on PATH. Load a module or install it in your job image." >&2
  exit 1
fi

if curl -fsS "$PREY_OLLAMA_URL/api/tags" >/dev/null 2>&1; then
  echo "ollama already up at $PREY_OLLAMA_URL"
  exit 0
fi

export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS
log="$PREY_RUNS/ollama-${SLURM_JOB_ID:-local}.log"
nohup ollama serve > "$log" 2>&1 &
echo "starting ollama; log $log"
for _ in $(seq 1 60); do
  if curl -fsS "$PREY_OLLAMA_URL/api/tags" >/dev/null 2>&1; then
    echo "ollama up"
    exit 0
  fi
  sleep 2
done
echo "ollama did not start; see $log" >&2
exit 1
