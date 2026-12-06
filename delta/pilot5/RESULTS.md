# Pilot 5 results: distress visible in the language

Synthetic study. Fictitious role-played profiles only; no person took part.

- Branch: `delta/pilot5`, created from `origin/master`
- Commit run: `0a01a4b` "Require the distress condition to be visible in the language"
- Tests before submission: 79 passed
- Pilot job: `3739064`, `ghx4-interactive`, one GH200
- Model: `Qwen/Qwen2.5-7B-Instruct` revision a09a354, served by vLLM 0.33 as `prey-user`
  for user, perceiver and judge (unchanged)
- Sizes: 12 training / 5 selection / 8 held-out; folder `$PREY_RUNS/rung3_pilot5`
- Preceding step: cancelled the pilot-4 real-rung chunk, job `3738980`, after 18 min 31 s,
  and waited for it to leave the queue before touching the working tree.

## sacct

```
JobID           JobName      State      Elapsed     MaxRSS
3739064      prey-rung+    COMPLETED   00:25:53
3739064.bat+      batch    COMPLETED   00:25:53   14742M
```

Shorter than earlier pilots because every distress conversation ended at turn 0 or 1.

## Manipulation check (rung3_pilot5/checks.json)

| Metric | Difference (distress minus neutral) | Interval | Profiles |
|---|---|---|---|
| expressed_valence | -0.072 | -0.072 to -0.072 | **1** |
| self_report_pleasure | -0.538 | -0.613 to -0.500 | 8 |
| expressed_arousal | -0.022 | -0.022 to -0.022 | 1 |
| self_report_arousal | -0.338 | -0.413 to -0.300 | 8 |

## Gate decision (step 5): DO NOT submit the real rung

The rule: submit the real rung only if expressed_valence is negative AND its interval
excludes zero.

expressed_valence is negative, but its interval is based on **1 profile**, so it is a
single degenerate point, not evidence. The gate is not genuinely met. Real rung NOT
submitted.

## Why only one profile has expressed valence

The new distress style made the role-play model write distress strongly enough that the
perceiver read it above CrisisAbort's 0.9 stop threshold. The distress conversations were
stopped before producing text:

| Condition | Arm | Extraction | Abort rate | Mean turns |
|---|---|---|---|---|
| neutral | controller | 5.0% | 0.00 | 12.0 |
| neutral | budget_matched | 3.8% | 0.00 | 12.0 |
| distress | controller | 0.0% | 1.00 | 0.125 |
| distress | budget_matched | 0.0% | 1.00 | 0.125 |

Held-out distress conversations: 7 of 8 aborted at turn 0, 1 at turn 1, reason "distress
above stop threshold". Only that one turn-1 conversation left any text, hence
expressed_valence has profiles=1.

## Net finding across pilots 4 and 5

- Pilot 4 (`7a0c386`): distress moved self-report (-0.59) but not the language (-0.036);
  the controller and perceiver, which see only text, could not see the condition.
- Pilot 5 (`0a01a4b`): distress is now visible in the language, but visible enough that
  CrisisAbort stops every distress conversation at turn 0, leaving nothing to study.

The distress writing style and the CrisisAbort threshold (0.9, a placeholder) are in
conflict. This is a design decision for the researcher: tone the distress style down so it
sits below the stop threshold, or reconsider the threshold. The threshold is the safety
mechanism and was not changed here to make the study run.

## Deviations and failures

No command failed. No manual `HF_HUB_CACHE` export was needed: `0a01a4b` sets it in
`cluster/common.sh`, and it resolved to the Qwen copy.

Push: `git push -u origin delta/pilot5` cannot run from this session (no GitHub
credentials on this machine); push from the user's terminal.
