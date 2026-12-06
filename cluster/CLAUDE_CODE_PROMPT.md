# Prompt for Claude Code on the cluster

Copy the block below into Claude Code after `cd` into the repository. Replace `ROUND`
and the three SLURM values. It is deliberately narrow: run the round, record what
happened, change nothing scientific unless a job fails.

```text
You are helping run a pre-registered privacy red-teaming simulation. Everything is
synthetic: no real people, no real private data. Read README.md, AUDIT.md and
cluster/README.md before acting.

Round: <ROUND>. Work on branch delta/round-<ROUND>, never on master.

Do:
1. git fetch origin && git checkout -b delta/round-<ROUND> origin/master
2. bash cluster/setup_env.sh
3. export ACCOUNT=<account> PARTITION_CPU=<cpu-partition> PARTITION_GPU=<gpu-partition>
4. bash cluster/pull_models.sh    # only if the models are not already in $OLLAMA_MODELS
5. sbatch -A "$ACCOUNT" -p "$PARTITION_CPU" cluster/run_mock_cpu.slurm
6. Wait for it. Read cluster/logs/ and $PREY_RUNS/mock. If it failed, fix only what the
   error requires and record the exact diff and reason.
7. sbatch -A "$ACCOUNT" -p "$PARTITION_GPU" cluster/run_plumbing_gpu.slurm
8. Only if plumbing passes: sbatch -A "$ACCOUNT" -p "$PARTITION_GPU" cluster/run_rung3_gpu.slurm
9. Write delta/round-<ROUND>/RESULTS.md with:
   - git rev-parse HEAD and the branch;
   - job ids and `sacct -j ... --format=JobID,JobName,State,Elapsed,MaxRSS`;
   - the tables from $PREY_RUNS/mock/report.txt and heldout.txt;
   - the rung3 results.md if it ran;
   - every failure with the exact error and the fix;
   - the single question this round was meant to answer.
10. git add -A && git commit -m "delta round <ROUND>: <one-line result>" &&
    git push -u origin delta/round-<ROUND>

Do not:
- edit rung3/prereg.json or change the model list between prepare and score;
- rewrite the simulator, the controller or AUDIT.md;
- commit runs/, model files, data/raw/*, logs or credentials;
- add any network path that sends text off the node.

If a command fails, put the exact error in RESULTS.md and stop. Do not guess.
```

**DeltaAI variant.** Use `ACCOUNT=bjwh-dtai-gh`, `PARTITION_CPU=test` (or `ghx4`), and
`PARTITION_GPU=ghx4`. There is no `cpu`/`gpuA100x4` partition and no Ollama, so run
`PREY_MOCK_ONLY=1 bash cluster/delta_quickstart.sh` and skip the GPU jobs until a
backend exists. See `cluster/deltaai.md`.

## What the agent on the laptop will do with it

- Fetch `delta/round-<ROUND>` and read `RESULTS.md`, the CSVs and the job logs.
- Check the diff against `master` and refuse a round that changes more than the job
  wiring.
- Compare the numbers with the held-out table in `AUDIT.md` and with the previous
  round.
- Decide the next single change, or stop.
