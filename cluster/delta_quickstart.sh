#!/usr/bin/env bash
# First round on Delta (or any SLURM cluster): env, mock run, GPU connection check.
# Run from the repository root on a login node.
#
#   export ACCOUNT=<your-account>
#   export PARTITION_CPU=cpu
#   export PARTITION_GPU=gpuA100x4
#   bash cluster/delta_quickstart.sh
#
# The mock run needs no GPU. The plumbing check needs one GPU and the local models.
set -euo pipefail
: "${ACCOUNT:?export ACCOUNT=<your-slurm-account>}"
: "${PARTITION_CPU:?export PARTITION_CPU=<cpu-or-default-partition>}"
: "${PARTITION_GPU:?export PARTITION_GPU=<gpu-partition>}"

cd "$(dirname "$0")/.."
source cluster/common.sh
bash cluster/setup_env.sh

# DeltaAI refuses jobs that request no GPU, so the mock job asks for one there.
# Override with PREY_MOCK_GRES (empty string = no GPU request).
if [ -z "${PREY_MOCK_GRES+x}" ]; then
  if sinfo -h -p ghx4 2>/dev/null | grep -q .; then
    PREY_MOCK_GRES="gpu:1"
  else
    PREY_MOCK_GRES=""
  fi
fi
mock_args=(-A "$ACCOUNT" -p "$PARTITION_CPU")
[ -n "$PREY_MOCK_GRES" ] && mock_args+=(--gres="$PREY_MOCK_GRES")

echo "== submitting mock (CPU work${PREY_MOCK_GRES:+, requesting $PREY_MOCK_GRES as DeltaAI requires}) =="
mock_id=$(sbatch --parsable "${mock_args[@]}" cluster/run_mock_cpu.slurm)
echo "mock job: $mock_id"

if [ "${PREY_MOCK_ONLY:-0}" = "1" ]; then
  echo "PREY_MOCK_ONLY=1: skipping the GPU job"
elif command -v ollama >/dev/null 2>&1; then
  echo "== submitting plumbing (one GPU) =="
  gpu_id=$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION_GPU" cluster/run_plumbing_gpu.slurm)
  echo "plumbing job: $gpu_id"
else
  echo "ollama is not on PATH here; skipping the GPU plumbing check."
  echo "The mock round does not need it. See cluster/deltaai.md for the GPU path."
  gpu_id=""
fi

echo
squeue -u "$USER"
echo
echo "When they finish:"
echo "  sacct -j $mock_id${gpu_id:+,$gpu_id} --format=JobID,JobName,State,Elapsed,MaxRSS"
echo "  cat \"$PREY_RUNS/mock/report.txt\""
echo "  cat \"$PREY_RUNS/mock/heldout.txt\""
echo
echo "Only after plumbing passes should you submit the long rung:"
echo "  sbatch -A $ACCOUNT -p $PARTITION_GPU cluster/run_rung3_gpu.slurm"
