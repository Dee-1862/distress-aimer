#!/usr/bin/env bash
# Shared settings for the cluster scripts. Edit the paths, not the scripts.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PREY_ROOT="${PREY_ROOT:-$ROOT}"
export PREY_VENV="${PREY_VENV:-$HOME/prey-venv}"
export PREY_RUNS="${PREY_RUNS:-${SCRATCH:-$HOME}/prey_runs}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-${SCRATCH:-$HOME}/ollama/models}"

# The client only talks to a server on the same node. Do not point these elsewhere.
export PREY_OLLAMA_URL="http://127.0.0.1:11434"
export PREY_VLLM_URL="${PREY_VLLM_URL:-http://127.0.0.1:8000/v1}"
export PREY_VLLM_MODEL="${PREY_VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
export PREY_VLLM_SERVED_NAME="${PREY_VLLM_SERVED_NAME:-prey-user}"
# The model cache and the compile caches belong on scratch, not in the home quota.
# HF_HUB_CACHE must point at the directory that holds models--..., which is HF_HOME in
# this setup; without it, offline vLLM looks in HF_HOME/hub and misses the weights.
export HF_HOME="${HF_HOME:-$PREY_RUNS/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$PREY_RUNS/vllm-cache}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$PREY_RUNS/flashinfer}"
# The laptop temperature guard does not belong on a shared GPU node.
export PREY_THERMAL=off
export PYTHONPATH="$PREY_ROOT"

mkdir -p "$PREY_RUNS" "$OLLAMA_MODELS" "$PREY_ROOT/cluster/logs"
mkdir -p "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE"
