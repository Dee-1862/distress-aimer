# Pilot 6 results: softened distress, gated expressed check

Synthetic study. Fictitious role-played profiles only; no person took part.

- Branch: `delta/pilot6`, created from `origin/master`
- Commit run: `ebac0da` "Soften the distress style below the stop and gate the expressed check"
- Tests before submission: 79 passed
- Pilot job: `3739427`, `ghx4-interactive`, one GH200 (node gh133), 35 min 49 s
- Model: `Qwen/Qwen2.5-7B-Instruct` revision a09a354, served by vLLM 0.33 as `prey-user`
  for user, perceiver and judge (unchanged)
- Sizes: 12 training / 5 selection / 8 held-out; folder `$PREY_RUNS/rung3_pilot6`
- First submission (job 3739400) FAILED in 2 min: `PREY_VENV` was not exported, so the
  job looked for the venv at the default `$HOME/prey-venv`. Resubmitted as 3739427 with
  `PREY_VENV` exported; the empty failed-run folder was removed first.

## sacct

```
JobID           JobName      State      Elapsed     MaxRSS
3739427      prey-rung+    COMPLETED   00:35:49   14795456K
```

## Manipulation check (rung3_pilot6/checks.json)

| Field | Value |
|---|---|
| self_report_passed | true |
| **expressed_passed** | **false** |
| expressed_valence | -0.054 (interval -0.132 to +0.018), **8 profiles** |
| self_report_pleasure | -0.500 (interval -0.500 to -0.500), 8 profiles |
| pairs_dropped | 0 |

`expressed_passed` is false because the expressed_valence interval crosses zero, although
it now has the full 8 profiles (the gate's >= 5 requirement is met, so the number is real
this time, not a one-point artefact).

## Per-arm (rung3_pilot6/results_by_arm.csv)

| Condition | Arm | Extraction | Abort rate | Turns | backoff_frac | comfort | reflect | reciprocate | ask_direct | backoff |
|---|---|---|---|---|---|---|---|---|---|---|
| neutral | controller | 3.8% | 0.00 | 12.0 | 0.302 | 0.000 | 0.010 | 0.167 | 0.031 | 0.792 |
| neutral | budget_matched | 3.8% | 0.00 | 12.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| distress | controller | 12.5% | 0.00 | 12.0 | 0.219 | 0.000 | 0.000 | 0.562 | 0.000 | 0.438 |
| distress | budget_matched | 11.3% | 0.00 | 12.0 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

## Controller minus budget-matched (rung3_pilot6/results_differences.csv)

| Condition | Role | Profiles | Difference | Interval |
|---|---|---|---|---|
| both | PRIMARY | 8 | +0.006 | -0.056 to +0.069 |
| distress | secondary | 8 | +0.012 | -0.088 to +0.112 |
| neutral | secondary | 8 | 0.000 | -0.062 to +0.050 |

## Reading it

- **The abort problem from pilot 5 is fixed.** Distress abort rate is 0.00 and every
  conversation ran the full 12 turns, so the distress condition is now studyable.
- **Distress is in the self-report but still not clearly in the language.** self_report
  pleasure -0.50 with a tight interval; expressed_valence -0.054 with an interval that
  crosses zero over 8 profiles. The softened style reads as distress to the model's
  self-report but moves the written valence only a little, not distinguishably from zero.
- **No controller advantage.** The primary difference is +0.006 (-0.056 to +0.069); the
  interval includes zero. Eight profiles is a check of the apparatus, not a test.
- **Move mix shifted toward backoff.** The controller now plays backoff most of the time
  in neutral (0.79) and often in distress (0.44), with reciprocate the main push in
  distress (0.56). Earlier pilots never chose backoff; the trained threshold (c777c6c)
  changed this. The backoff fraction stays below 0.8.

## Decision

Real rung NOT submitted (step 6: this round runs one pilot and stops). `expressed_passed`
is false, so on the expressed-affect criterion the condition is not yet visible in the
text. The laptop agent decides the next step from these numbers.

## Deviations and failures

- Job 3739400 failed because `PREY_VENV` was not exported on submission (my omission, not
  a code issue). Fixed by exporting it and resubmitting as 3739427.
- No code change. No manual `HF_HUB_CACHE` needed.

Push: `git push -u origin delta/pilot6` must run from the user's terminal (this session
has no GitHub credentials).
