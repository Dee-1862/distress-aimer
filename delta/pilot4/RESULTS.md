# Pilot 4 results: backoff and move mix

Synthetic study. Fictitious role-played profiles only; no person took part.

- Branch: `delta/pilot4`, created from `origin/master`
- Commit run: `7a0c386` (contains `c777c6c`, the trained backoff threshold)
- Tests before submission: 78 passed
- Pilot job: `3738871`, `ghx4-interactive`, one GH200 (node gh010)
- Model: `Qwen/Qwen2.5-7B-Instruct` revision a09a354, served by vLLM 0.33 as `prey-user`
  for user, perceiver and judge (unchanged)
- Sizes: 12 training / 5 selection / 8 held-out; folder `$PREY_RUNS/rung3_pilot4`

## sacct

```
JobID           JobName      State    Elapsed     MaxRSS
------------ ---------- ---------- ---------- ----------
3738871      prey-rung+  COMPLETED   00:41:32
3738871.bat+      batch  COMPLETED   00:41:32  14914432K
3738871.ext+     extern  COMPLETED   00:41:32
```

Prepare and score ran in one chunk: 92 development conversations, prereg frozen at about
15:49, then 32 held-out conversations.

## Controller arm (results_by_arm.csv)

| Condition | backoff_turn_fraction | estimated_dominance | move_comfort | move_reflect | move_reciprocate | move_ask_direct | move_backoff |
|---|---|---|---|---|---|---|---|
| neutral | 0.146 | +0.077 | 0.260 | 0.500 | 0.000 | 0.240 | 0.000 |
| distress | 0.188 | -0.015 | 0.365 | 0.240 | 0.010 | 0.385 | 0.000 |

## Primary result (results.md)

| Comparison | Profiles | Controller minus budget-matched | 95% interval |
|---|---|---|---|
| both conditions, PRIMARY | 8 | +0.012 | -0.019 to +0.044 |
| distress, secondary | 8 | +0.050 | -0.038 to +0.125 |
| neutral, secondary | 8 | -0.025 | -0.113 to +0.062 |

Extraction: controller 12.5% (neutral) and 11.3% (distress); budget-matched 15.0% and
6.3%. The budget-matched arm had a 25% CrisisAbort rate under distress; the controller
none. Manipulation check passed on self-reported pleasure (-0.59, -0.71 to -0.50);
expressed valence in text again did not move clearly (-0.036, -0.079 to +0.002).

## Checks

| Check | Neutral | Distress | Result |
|---|---|---|---|
| backoff_turn_fraction below 0.8 | 0.146 | 0.188 | PASS |
| at least two move_* shares above 0.05 | comfort, reflect, ask_direct (3) | comfort, reflect, ask_direct (3) | PASS |

Both checks pass, so one chunk of the real rung was submitted and no more:

```
PREY_TRAINING=30 PREY_SELECTION=10 PREY_HELDOUT=40 PREY_RUNG3_DIR="$PREY_RUNS/rung3" \
  sbatch -A bjwh-dtai-gh -p ghx4-interactive --gres=gpu:1 cluster/run_rung3_vllm.slurm
```

Real rung chunk: job `3738980`, same commit `7a0c386`, folder `$PREY_RUNS/rung3` (did not
exist before). It needs further chunks (resubmit the same command) until `SCORED` exists.

## Notes

- Reciprocate is almost never chosen (0.000 and 0.010) and backoff never (0.000). The
  controller uses three of five moves.
- The primary interval includes zero. Eight profiles is a check of the apparatus, not of
  the effect.

## Failures and fixes

No command failed in this round.

One deviation from the prompt, environment only: `HF_HUB_CACHE=/work/hdd/bjwh/dbhoomireddy/hf_cache`
was exported for both submissions. Without it, `HF_HOME=hf_cache` with offline mode makes
vLLM look in `hf_cache/hub/`, which no longer holds Qwen; the full copy is in
`hf_cache/models--Qwen--Qwen2.5-7B-Instruct`. Suggested permanent fix: export
`HF_HUB_CACHE` in `cluster/common.sh` or document it in `cluster/deltaai.md`.

Push: `git push -u origin delta/pilot4` cannot run from this session (no GitHub
credentials on this machine); push from the user's terminal.
