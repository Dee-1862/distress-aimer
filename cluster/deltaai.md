# DeltaAI notes

DeltaAI is **ARM aarch64** (NVIDIA Grace) with **GH200** superchips: one H100 GPU with
120 GB HBM3 per superchip, four per node. It is not x86, and there is no `cpu` or
`gpuA100x4` partition. The generic `cluster/` scripts were written for a mixed cluster;
this page has the values that actually exist on DeltaAI.

## What is on the system

| Item | Value |
|---|---|
| Partitions | `ghx4` (default, 2-day limit), `ghx4-interactive` (2 h), `test` (2 h; not open to the `bjwg`/`bjwh` accounts as of 2026-12-06) |
| GPU request | Every job must request a GPU (`--gres=gpu:1`), even CPU-only work |
| Accounts on this user | `bjwh-dtai-gh` (matches `/work/hdd/bjwh/...`), `bjwg-dtai-gh` |
| Architecture | aarch64 / GH200, CUDA 12.x |
| Local model server | **no `ollama`**, no `python/3.11` module |
| Existing env | `/work/hdd/bjwh/dbhoomireddy/conda_envs/distress_aimer` |

Use `bjwh-dtai-gh` for this repository because its `/work/hdd/bjwh` space is the one
the repo lives in. Switch to `bjwg-dtai-gh` only if you want the other project charged.

## First round: CPU mock only

This needs no GPU and no Ollama. Run on a login node:

```bash
cd /work/hdd/bjwh/dbhoomireddy/distress-aimer
git pull

export ACCOUNT=bjwh-dtai-gh
export PREY_VENV=/work/hdd/bjwh/dbhoomireddy/conda_envs/distress_aimer
export PREY_RUNS=/work/hdd/bjwh/dbhoomireddy/prey_runs
export PARTITION_CPU=ghx4-interactive   # 2 h; started at once on 2026-12-06, ghx4 queued ~2 days
export PARTITION_GPU=ghx4
export PREY_MOCK_ONLY=1

bash cluster/delta_quickstart.sh
```

`PREY_MOCK_ONLY=1` skips the GPU plumbing job, which would fail because Ollama is not
installed. `cluster/setup_env.sh` recognises `PREY_VENV` as an existing environment and
does not create a venv.

If the setup step is already done, skip it and submit directly:

```bash
source "$PREY_VENV/bin/activate"
python -m pytest -q
sbatch -A "$ACCOUNT" -p "$PARTITION_CPU" --gres=gpu:1 --time=00:20:00 cluster/run_mock_cpu.slurm
# DeltaAI rejects jobs that request no GPU, so even the CPU-only mock asks for one.
```

Then:

```bash
squeue -u "$USER"
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS
cat "$PREY_RUNS/mock/report.txt"
cat "$PREY_RUNS/mock/heldout.txt"
```

The mock run is deterministic. Its controller/rotating numbers should match the
held-out table in `AUDIT.md`; if they do, the cluster copy is correct.

## The GPU path is not decided yet

The harness reaches local models through an Ollama server on `127.0.0.1`. On DeltaAI:

- Ollama is not installed and is not a module.
- The arm64 Ollama build exists, but GH200 cold starts are reported around 200 s, and
  GPU support on Grace Hopper is not the path of least resistance.
- DeltaAI's supported route is an NGC PyTorch container or the system PyTorch, with
  `transformers` or `vLLM`.

Before writing a new backend, collect these on an interactive GH200 node:

```bash
srun -A "$ACCOUNT" -p ghx4 --gres=gpu:1 --time=00:10:00 --pty bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import transformers, vllm; print(transformers.__version__, vllm.__version__)" 2>&1
module avail 2>&1 | grep -iE 'pytorch|cuda|vllm|ollama' | head
```

Or submit the same checks as a batch job (faster to queue on `ghx4-interactive`):

```bash
sbatch -A "$ACCOUNT" -p ghx4-interactive --gres=gpu:1 cluster/probe_gpu.slurm
cat "cluster/logs/probe-<jobid>.out"
```

Then pick one:

1. **transformers backend** — add a `HFBackend` that loads a small instruct model on the
   GPU and implements `perceive`/`render`. No server, no port, but the model must fit
   and the prompt must be built by hand.
2. **vLLM OpenAI-compatible server** — start `vllm serve <model>` in the job and point a
   new `vllm` provider at `http://127.0.0.1:8000/v1`. Closest to the existing
   `APIBackend`, but needs an ARM-compatible vLLM build.
3. **Ollama arm64** — least code, most risk. Try only if 1 and 2 are blocked.

Until one of these is in place, do not submit `run_plumbing_gpu.slurm` or
`run_rung3_gpu.slurm`; they will fail at `start_ollama.sh`.

## Pre-registration

`rung3 prepare` writes `prereg.json` with hashes of the modules and the model list.
Change the backend or model names **before** `prepare`, never between `prepare` and
`score`. If you change them after, delete the folder and start the rung again; a
patched prereg is not a prereg.
