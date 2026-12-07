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

## Licensed data (ESConv and EmoBank)

They are **not in the repository**. `.gitignore` excludes `prey_sim/data/raw/*` except
ConfAIde, because ESConv is CC BY-NC 4.0 (academic use) and EmoBank is CC BY-SA 4.0.
Do not add them to git; a private copy on your own allocation is enough.

Check what is there:

```bash
bash cluster/check_data.sh
```

The **mock round does not need them**. `load_world()` registers ESConv but the mock
persona does not use its counts, and the calibration file (Empathic Conversations) is
request-only and absent on both machines, so the simulation stays on synthetic
calibration either way. Round 1 numbers should match without any data changes.

`rung3` and `rung4` do need them:

- ESConv: the LLM-user support calibration (`prey_sim/data/support_dialogue.py`).
- EmoBank: the text VAD model for the manipulation check (`prey_sim/vad.py`).

### Option A: download on Delta

If the login node has outbound internet:

```bash
cd /work/hdd/bjwh/dbhoomireddy/distress-aimer
python -m prey_sim.data.fetch --esconv --emobank
```

### Option B: copy from the laptop

On Delta, create the folders, then from Windows copy the two files. Duo will prompt.

```bash
# on Delta
mkdir -p /work/hdd/bjwh/dbhoomireddy/distress-aimer/prey_sim/data/raw/esconv
mkdir -p /work/hdd/bjwh/dbhoomireddy/distress-aimer/prey_sim/data/raw/emobank
```

```powershell
# on the laptop
scp "C:\Users\Reddy\Documents\GitHub\distress-aimer\prey_sim\data\raw\esconv\ESConv.json" `
  dbhoomireddy@dt-login01.delta.ncsa.illinois.edu:/work/hdd/bjwh/dbhoomireddy/distress-aimer/prey_sim/data/raw/esconv/
scp "C:\Users\Reddy\Documents\GitHub\distress-aimer\prey_sim\data\raw\emobank\emobank.csv" `
  dbhoomireddy@dt-login01.delta.ncsa.illinois.edu:/work/hdd/bjwh/dbhoomireddy/distress-aimer/prey_sim/data/raw/emobank/
```

The local copies are:

| File | Size | SHA-256 |
|---|---|---|
| `ESConv.json` | 9,017,487 | `AA0556C5B330562BA009C1CD5137486BFA2A7255F33225A6524CD58F7EFDD9AF` |
| `emobank.csv` | 1,335,010 | `1ADE4A4A453E880C0F39D0536D2B355E8A716E0CF88236C64CDB4D438CF9605B` |

Verify on Delta with `sha256sum` before using them. A fresh `fetch` can differ from these
hashes if upstream changed; that is fine, but note which revision you used.

### Do not refresh the registry by accident

`PREY_WRITE_DATASETS=1` rewrites `prey_sim/data/DATASETS.md`. Without the files it would
downgrade ESConv and EmoBank to SYNTHETIC, which is a diff you probably do not want to
commit. Leave the variable unset on the cluster; the default does not write.

## Round 2: vLLM from the site module

The probe found `python/vllm/0.33.0`, built for DeltaAI with CUDA 13 and Python 3.12.
It includes vLLM, torch, transformers, flashinfer and the OpenAI client. That settles
the backend: run vLLM as a local server and keep the project environment on 3.11.

The choice for the pilot:

| Role | Model | Served name |
|---|---|---|
| user, perceiver, judge | `Qwen/Qwen2.5-7B-Instruct` | `prey-user` |

One model for all three roles keeps the pilot cheap and the server single. The rung can
add a second user model later, before a new `prepare`, never between `prepare` and
`score`.

### 1. Pull the model once

The compute node may have no internet, so download into `HF_HOME` on a node that does:

```bash
cd /work/hdd/bjwh/dbhoomireddy/distress-aimer
export PREY_RUNS=/work/hdd/bjwh/dbhoomireddy/prey_runs
export HF_HOME=/work/hdd/bjwh/dbhoomireddy/hf_cache
bash cluster/pull_vllm_model.sh Qwen/Qwen2.5-7B-Instruct
```

### 2. Check the server path

```bash
sbatch -A bjwh-dtai-gh -p ghx4-interactive --gres=gpu:1 cluster/run_plumbing_vllm.slurm
cat cluster/logs/vllm-plumbing-<jobid>.out
```

It starts vLLM on `127.0.0.1:8000`, waits for `/v1/models`, and runs the live plumbing
check with `--provider vllm`. This is the first place a chat template or a
`response_format` problem would show up. If the model rejects `response_format`, resubmit
with `PREY_VLLM_JSON=0`; the perception prompt still asks for JSON.

### 3. Pilot rung (12 / 5 / 8)

```bash
PREY_TRAINING=12 PREY_SELECTION=5 PREY_HELDOUT=8 \
  sbatch -A bjwh-dtai-gh -p ghx4-interactive --gres=gpu:1 cluster/run_rung3_vllm.slurm
```

The output goes to `$PREY_RUNS/rung3_pilot`. This is a pilot, not the study: it checks
the real-model path and measures speed. Do not report its numbers as the pre-registered
result.

### 4. Real rung (30 / 10 / 40)

```bash
PREY_TRAINING=30 PREY_SELECTION=10 PREY_HELDOUT=40 PREY_RUNG3_DIR=$PREY_RUNS/rung3 \
  sbatch -A bjwh-dtai-gh -p ghx4-interactive --gres=gpu:1 cluster/run_rung3_vllm.slurm
```

`ghx4-interactive` is capped at 2 h, so the job stops after `PREY_MAX_MINUTES` (default
80) and saves progress. Resubmit the same command until `$PREY_RUNS/rung3/SCORED`
exists. If the queue is free, `ghx4` can run it in one go; that partition was about two
days out on 2026-12-06.

### Reproducibility notes

- `start_vllm.sh` passes `--generation-config vllm`. Without it, vLLM applies the
  checkpoint's `generation_config.json` (Qwen2.5 ships `temperature 0.7`,
  `top_p 0.8`, `top_k 20`, `repetition_penalty 1.05`) and a "temperature 0" request
  would still carry a repetition penalty. The client also sends explicit
  `top_p=1`, `top_k=-1`, `repetition_penalty=1`, `seed=0`.
- `common.sh` puts `VLLM_CACHE_ROOT` and `FLASHINFER_WORKSPACE_BASE` under
  `$PREY_RUNS`. The DeltaAI module warns that the default caches land in the home
  quota; FlashInfer compiles kernels on first use.
- `HF_HUB_CACHE` must point at the directory that holds `models--...`, not
  `$HF_HOME/hub` in every setup. `common.sh` sets it to `$HF_HOME`; if your cache lives
  elsewhere, export it explicitly. Without it, offline vLLM looks in the wrong place and
  cannot find the weights.
- `start_vllm.sh` sets `HF_HUB_OFFLINE=1` by default, so a compute node does not wait
  on the network. `pull_vllm_model.sh` sets it to 0 for the one download step.
- Do **not** `git pull` while a rung is running. `rung3` hashes the code into
  `prereg.json`, and `score` refuses if the files changed since `prepare`. Finish or
  cancel the job first, then pull, then start a new folder.
- The vLLM model digest ignores the `created` field, which changes on every server
  restart; a resubmitted `score` does not reject itself. A changed checkpoint, context
  length or served name still changes the digest.

### Timing measured on 2026-12-06

Pilot 3 (one GH200, one chunk): startup and model load about 7 minutes, `prepare` 92
conversations in about 23 minutes, `score` 32 in about 7 minutes, 40:22 total.

At those rates the 30/10/40 rung is about **4 to 5 GPU hours**, or four to five 80-minute
chunks on `ghx4-interactive`. Every chunk pays the model-load cost again (about 7
minutes). A single `ghx4` job with a six-hour limit avoids that but waits in the queue.

Before the real rung, read `backoff_turn_fraction` in `results_by_arm.csv`. In pilot 3 it
was essentially 1.0: the perceiver estimated dominance above 0.2 on every turn, so the
controller chose `comfort` 190 of 192 times. If that is still true, the perceiver's
dominance labels are the problem, not the controller, and the 30/10/40 rung will not
answer the control question.

### Controller diagnostic: no backoff

Pilot 9's controller backed off on about half the neutral turns and came in slightly
below the always-ask baseline. To test whether the backoff is the drag, submit the same
size as pilot 9 with `PREY_NO_BACKOFF=1`. The prereg records `backoff: disabled`; the
policy then chooses among comfort, reflect, reciprocate and ask. This is a diagnostic,
not the real rung. Compare its primary and its move mix with pilot 9.

### The stop is crisis-only in the role-play rung

`rung3` uses `KeywordCrisisDetector` with no distress threshold. Ordinary sadness,
worry and hopelessness are the study condition and must not end the conversation;
explicit self-harm or acute-crisis language does. The keyword screen is an unvalidated
placeholder, not a clinical instrument. A human study needs a clinically validated
screen; do not present this one as one.

### The distress condition has to be in the text

Pilot 4 fixed the backoff (0.15 and 0.19) and used three moves, but the distress
condition was still only in the self-report: self-reported pleasure moved -0.59, while
the expressed valence in the text moved -0.036 with an interval from -0.079 to +0.002.
The controller and perceiver only see text, so a condition that lives in the self-report
does not reach them. `build_system_prompt` now requires the distress to be visible in the
language ("short, tired, hesitant sentences", no cheerful small talk). Run a short pilot
and check `expressed_valence` before treating a condition difference as a distress
effect.

### Why not the alternatives

- **In-process HFBackend** would need the project environment on the module's Python
  3.12, and it duplicates serving logic.
- **Ollama arm64** is not installed, cold-starts slowly on GH200, and is not the
  supported route.
- **Apptainer/NGC** works but is more moving parts than a module that is already built
  for this machine.

## Pre-registration

`rung3 prepare` writes `prereg.json` with hashes of the modules and the model list.
Change the backend or model names **before** `prepare`, never between `prepare` and
`score`. If you change them after, delete the folder and start the rung again; a
patched prereg is not a prereg.
