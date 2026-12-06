# Claude Code prompt: pilot 4 verification

Copy the block below into Claude Code on DeltaAI after `cd` into the repository. It runs
one short verification round and stops. Do not start the 30/10/40 rung from this prompt
unless the two checks in step 7 pass; even then, submit one chunk and stop.

```text
You are running a verification round for a synthetic privacy red-teaming study on
DeltaAI. Everything is simulated: no real people, no real private data. Read README.md,
AUDIT.md and cluster/deltaai.md first.

Round: pilot4. Work on branch delta/pilot4, never on master.

Do:
1. git fetch origin && git checkout -b delta/pilot4 origin/master
   git rev-parse HEAD            # must be c777c6c or later
2. export ACCOUNT=bjwh-dtai-gh
   export PREY_RUNS=/work/hdd/bjwh/dbhoomireddy/prey_runs
   export HF_HOME=/work/hdd/bjwh/dbhoomireddy/hf_cache
   export PREY_VENV=/work/hdd/bjwh/dbhoomireddy/conda_envs/distress_aimer
3. source "$PREY_VENV/bin/activate"
   python -m pytest -q
4. Submit the pilot:
   PREY_TRAINING=12 PREY_SELECTION=5 PREY_HELDOUT=8 \
   PREY_RUNG3_DIR="$PREY_RUNS/rung3_pilot4" \
     sbatch -A "$ACCOUNT" -p ghx4-interactive --gres=gpu:1 cluster/run_rung3_vllm.slurm
5. Wait for it. Record `sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS`.
6. Read `$PREY_RUNS/rung3_pilot4/results_by_arm.csv` and report these columns for the
   controller arm, both conditions:
   - backoff_turn_fraction
   - estimated_dominance
   - move_comfort, move_reflect, move_reciprocate, move_ask_direct
   Also report the primary controller-minus-baseline number and its interval from
   results.md.
7. Two checks:
   - backoff_turn_fraction is below 0.8;
   - at least two of the move_* shares are above 0.05.
   If both hold, submit ONE chunk of the real rung and then stop:
   PREY_TRAINING=30 PREY_SELECTION=10 PREY_HELDOUT=40 \
   PREY_RUNG3_DIR="$PREY_RUNS/rung3" \
     sbatch -A "$ACCOUNT" -p ghx4-interactive --gres=gpu:1 cluster/run_rung3_vllm.slurm
   If either check fails, do not submit the real rung.
8. Copy results.md, results_differences.csv, results_by_arm.csv, checks.json,
   prereg.json and sacct output into results/deltaai_2026-12-06/rung3_pilot4/.
9. Write delta/pilot4/RESULTS.md with: commit, job id, the table, the two checks and
   their pass/fail, any failure and the exact fix.
10. git add -A && git commit -m "delta pilot4: backoff and move mix" &&
    git push -u origin delta/pilot4

Do not:
- edit rung3/prereg.json or change the model list between prepare and score;
- git pull while the job is running;
- commit runs/, model weights, data/raw, or credentials;
- change the judge model.

If a command fails, put the exact error in RESULTS.md and stop.
```

## Why these two checks

Pilot 3 chose `comfort` on 190 of 192 controller turns because the backoff fired on every
turn. The fix estimates the backoff threshold from the 80th percentile of the training
dominance labels, so at most about a fifth of turns should back off. If
`backoff_turn_fraction` is still near 1.0, the perceiver's dominance scale is still the
problem and the 30/10/40 rung would not answer the control question.
