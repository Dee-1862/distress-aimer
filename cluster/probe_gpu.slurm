#!/usr/bin/env bash
#SBATCH --job-name=prey-probe
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=cluster/logs/probe-%j.out
#SBATCH --error=cluster/logs/probe-%j.err
#
# Report what a GPU node actually offers, so the next backend is chosen from facts.
set -euo pipefail
# SLURM runs a copy of this script from its spool directory, so $0 does not point
# into the repo. Submit from the repository root; SLURM_SUBMIT_DIR is that root.
PREY_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
if [ ! -f "$PREY_ROOT/cluster/common.sh" ]; then
  echo "submit from the repository root (cluster/common.sh not found under $PREY_ROOT)" >&2
  exit 1
fi
export PREY_ROOT
source "$PREY_ROOT/cluster/common.sh"
source "$PREY_VENV/bin/activate"
cd "$PREY_ROOT"

echo "== host =="
hostname
date
echo

echo "== gpu =="
nvidia-smi || true
echo

echo "== python =="
python - <<'PY' || true
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device", torch.cuda.get_device_name(0))
        print("capability", torch.cuda.get_device_capability(0))
except Exception as error:
    print("torch error:", repr(error))
PY
echo

echo "== libraries =="
python - <<'PY' || true
for name in ("transformers", "vllm", "accelerate", "sentencepiece", "ollama"):
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "?"))
    except Exception as error:
        print(name, "missing:", repr(error))
PY
echo

echo "== modules =="
(module avail 2>&1 || true) | grep -iE "pytorch|cuda|vllm|ollama" | head -50 || true
echo

echo "== vllm module =="
(
  module load python/vllm/0.33.0 2>/dev/null
  command -v vllm || true
  python - <<'PY' || true
try:
    import torch, vllm
    print("vllm", vllm.__version__, "torch", torch.__version__,
          "cuda", torch.cuda.is_available())
except Exception as error:
    print("vllm module error:", repr(error))
PY
) || true
