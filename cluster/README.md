# Running PREY-sim on a cluster

> **On DeltaAI, read [`deltaai.md`](deltaai.md) instead of the generic first-round block
> below.** DeltaAI is ARM/GH200, has no `cpu` or `gpuA100x4` partition, and has no
> Ollama installed. The generic scripts assume a mixed x86 cluster.

The mock experiments are CPU-only and finish in under a minute on a laptop. A GPU is
only needed for the **language-model rungs**: `prey_sim.rung3`, `prey_sim.llm_user` and
`prey_sim.plumbing --live`. This folder puts those on a SLURM GPU node and keeps the
laptop as the place that submits and reads results.

## What goes where

| Part | Runs on | Why |
|---|---|---|
| `prey_sim.experiment --mock`, `report`, `showcase` | login node or CPU job | numpy/sklearn only, no GPU |
| `prey_sim.rung3 prepare/score` | GPU node | the role-play user and the judge are local models |
| `prey_sim.plumbing --provider ollama --live` | GPU node | connection/accounting check |
| Ollama server | same GPU node as the job | the client only talks to `127.0.0.1`, by design |

`prey_sim.ollama_client` refuses a non-local Ollama URL. That is deliberate: text never
leaves the node. On the cluster the server and the job share the node, so `127.0.0.1`
works.

## What the agent needs to drive it

There is one real obstacle: **the Illinois clusters require Duo MFA on every login**,
and general users cannot replace it with an SSH key.

- **ICC** (`cc-login.campuscluster.illinois.edu`): NetID password, then a Duo push or
  passcode. A key can be the first factor, but Duo is still the second.
- **Delta** (`dt-login01.delta.ncsa.illinois.edu` / `login.delta.ncsa.illinois.edu`):
  NCSA password plus NCSA Duo. SSH key pairs are disabled for general use.

Both login nodes answer on port 22 from this laptop. `github.com:22` also answers, so
the network is not blocking SSH; `bridges2.psc.edu:22` timed out, so that configured
entry needs the PSC VPN or is stale.

There are two workable modes.

### Mode A: you authenticate once, the agent reuses the socket (best)

Windows OpenSSH cannot multiplex connections, but the WSL Ubuntu install on this laptop
can. In WSL:

```bash
# one time, interactive: complete Duo and leave the master open
ssh -M -S /tmp/prey-icc.sock -o ControlPersist=8h \
    <netid>@cc-login.campuscluster.illinois.edu
# leave that shell open; from another shell, this must NOT ask for Duo again:
ssh -S /tmp/prey-icc.sock <netid>@cc-login.campuscluster.illinois.edu 'hostname'
```

Once the socket exists I can run, from Windows:

```powershell
wsl -d Ubuntu -- ssh -S /tmp/prey-icc.sock <netid>@cc-login.campuscluster.illinois.edu "cd <path> && sbatch cluster/run_rung3_gpu.slurm"
```

The socket dies when Duo expires or WSL restarts; you re-authenticate and I continue.

### Mode B: you run the scripts, I prepare and read the results

If the socket is not acceptable, submit the jobs yourself:

```bash
cd <path>
sbatch cluster/run_mock_cpu.slurm
sbatch cluster/run_rung3_gpu.slurm
```

Paste `squeue`/`sacct` output or copy `$PREY_RUNS` back; I can read the logs and the
CSVs and tell you what to change. This needs no agent access at all.

Run the diagnostic if you are unsure:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File cluster/check_ssh.ps1 `
    -HostName cc-login.campuscluster.illinois.edu -User <netid>
```

It reports DNS, TCP 22, key auth and whether `sbatch` is on the far side, with an exit
code for each failure.

Tell me these four things and I can wire the rest:

1. login host: ICC or Delta (or another system);
2. your username on it;
3. the path where the repository is (or should be cloned);
4. SLURM partition and account, and the GPU type.

## One-time setup

```bash
# on the cluster login node, once
git clone <your-fork-url> ~/distress-aimer     # or rsync it from the laptop
cd ~/distress-aimer
bash cluster/setup_env.sh                      # venv + requirements + tests
```

`setup_env.sh` reads `cluster/common.sh`. Edit the paths there first: `$PREY_ROOT`,
`$PREY_VENV`, and the scratch folder. It does **not** pull models; see below.

## Models

Ollama stores models in `OLLAMA_MODELS`. Point it at scratch so a pull survives the
job:

```bash
export OLLAMA_MODELS=$SCRATCH/ollama/models
ollama pull qwen3.5:4b
ollama pull granite4.2:3b
```

Pull on a node that has outbound internet. Compute nodes often do not. If the login
node has no internet either, download the model files on the laptop and copy them into
`$OLLAMA_MODELS`, or ask the cluster support to open the registry.

Ollama usually wants root to install. Without root, use a user-space tarball:

```bash
mkdir -p ~/ollama && cd ~/ollama
curl -L https://ollama.com/download/ollama-linux-amd64.tgz | tar -xz
export PATH=$HOME/ollama/bin:$PATH      # put this in common.sh or ~/.bashrc
```

Or ask whether the cluster has an `ollama` module and add the `module load` line to
`cluster/common.sh`.

## Submit

```bash
cd ~/distress-aimer
sbatch cluster/run_mock_cpu.slurm       # CPU, about a minute
sbatch cluster/run_plumbing_gpu.slurm   # one GPU, connectivity + accounting
sbatch cluster/run_rung3_gpu.slurm      # one GPU, the long role-play rung
squeue -u $USER
```

Logs land in `cluster/logs/`. Outputs go to `$PREY_RUNS` (default `$SCRATCH/prey_runs`),
never into the repository.

## Read results on the laptop

```bash
scp -r <user>@<login-host>:$SCRATCH/prey_runs ./runs/cluster
python -m prey_sim.report --run runs/cluster/mock
```

For a long rung, submit detached and check back; a dropped SSH session does not stop a
SLURM job.

## The laptop guard

`prey_sim.thermal` pauses at 78 C and refuses a model that spills out of GPU memory. On
a shared GPU node that is the scheduler's business, and the temperature reading may be
another job's. `cluster/common.sh` sets:

```bash
export PREY_THERMAL=off
```

which swaps `GuardedOllamaClient` for the plain `OllamaClient`. The spill check also
goes away; if you want it back, leave `PREY_THERMAL=on` and lower `PAUSE_AT_CELSIUS` in
`prey_sim/thermal.py` for the cluster, or add a cluster-specific guard.

## What is still not cluster-aware

- The model list in `rung3.py` is hard-coded (`qwen3.5:4b`, `granite4.2:3b`). Edit
  `REAL_USERS`, `REAL_PERCEIVER` and `REAL_JUDGE` for the models your allocation has.
- There is no multi-GPU or multi-node split. One job uses one GPU.
- The pre-registration hashes the modules, so change the model list before `prepare`,
  not between `prepare` and `score`.

## The round loop

Each round is one question and one branch.

1. I push `master` from the laptop (or you `git pull`).
2. On Delta, Claude Code creates `delta/round-N`, runs the round, writes
   `delta/round-N/RESULTS.md`, commits, and pushes the branch. The prompt is in
   [`CLAUDE_CODE_PROMPT.md`](CLAUDE_CODE_PROMPT.md).
3. I fetch the branch, read `RESULTS.md` and the artifacts, and check the diff. A round
   that changed scientific code without saying why is rejected.
4. I make the next single change, push `master`, and the loop repeats.

The stop rule should be written before the loop, not after seeing the numbers:

- keep a change only if it is positive on both mock backends and on held-out seeds,
  with the paired 95% interval excluding zero;
- do not chase extraction by tuning the persona assumptions; the sweep already shows
  the edge is conditional on the flip;
- stop after three consecutive rounds with no improvement and write the null up.

**Push access.** I can read the GitHub remote but I cannot push until the laptop has a
cached credential. Run `git push origin master` once in a terminal and complete the
Git Credential Manager prompt; after that I can push without a prompt. A GitHub SSH key
also works. Do not paste a token into this chat.

## Delta, first round

> DeltaAI users: use [`deltaai.md`](deltaai.md). The block below is for NCSA Delta
> (x86, `gpuA100x4`) or a similar SLURM system.

```bash
# login node
cd ~
git clone https://github.com/Dee-1862/distress-aimer.git   # first time only
cd distress-aimer
git pull

export ACCOUNT=<your-ncsa-account>
export PARTITION_CPU=cpu
export PARTITION_GPU=gpuA100x4        # match the GPU partition you are allowed
bash cluster/delta_quickstart.sh
```

That submits the CPU mock round and one GPU plumbing check. If the mock output matches
the held-out table in `AUDIT.md` and plumbing reconciles, submit the long rung:

```bash
sbatch -A "$ACCOUNT" -p "$PARTITION_GPU" cluster/run_rung3_gpu.slurm
```

