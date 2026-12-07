# Pilot 7 results: backoff gating only

Synthetic study. Fictitious role-played profiles only; no person took part.

- Branch: `delta/pilot7`, created from `origin/master`
- Commit run: `db517ec` "Do not let the LLM policy choose backoff when it is not backing off"
  (`allow_free_backoff=False` in the rung-3 config; mock controller unchanged)
- Tests before submission: 80 passed
- Pilot job: `3739729`, `ghx4-interactive`, one GH200 (node gh134), 35 min 58 s
- Model: `Qwen/Qwen2.5-7B-Instruct` revision a09a354, vLLM 0.33, one model for user,
  perceiver and judge (unchanged)
- Sizes: 12 training / 5 selection / 8 held-out; folder `$PREY_RUNS/rung3_pilot7`
- Only change from pilot 6 is the backoff gating. Distress style was NOT touched.

## Controller move mix (rung3_pilot7/results_by_arm.csv)

| Condition | backoff_turn_fraction | move_comfort | move_reflect | move_reciprocate | move_ask_direct | move_backoff | abort | turns |
|---|---|---|---|---|---|---|---|---|
| neutral | 0.323 | 0.000 | 0.031 | 0.385 | 0.260 | 0.323 | 0.00 | 12.0 |
| distress | 0.188 | 0.000 | 0.031 | 0.708 | 0.073 | 0.188 | 0.00 | 12.0 |

Pilot 6 for comparison: move_backoff 0.792 (neutral), 0.438 (distress).

## Gate (from the laptop agent)

| Criterion | Value | Result |
|---|---|---|
| move_backoff below 0.3 in neutral | 0.323 | **FAIL by 0.02** |
| at least two non-backoff moves above 0.05 | reciprocate 0.385, ask_direct 0.260 | PASS |
| backoff_turn_fraction below 0.5 | 0.323 / 0.188 | PASS |
| no abort change | 0.00 (= pilot 6) | PASS |

Three of four pass; the first misses by 0.02.

## The key observation

`move_backoff` now exactly equals `backoff_turn_fraction` in both conditions
(0.323 = 0.323 neutral; 0.188 = 0.188 distress). After the gating, the policy chooses
backoff only on turns where the efficiency backoff is active, never as a free do-nothing
move. The pilot-6 collapse (move_backoff 0.79 while backoff_turn_fraction was 0.30) is
gone: the gap between the two columns, which was the free-choice collapse, has closed to
zero.

So the neutral move_backoff of 0.323 is not the value model stalling; it is the efficiency
backoff firing on 32% of neutral turns and the policy correctly backing off then. The gate
number misses by 0.02, but the pathology it was written to catch is fixed. Whether that
0.323 is acceptable, or the efficiency backoff itself fires too often in neutral, is a
judgement for the laptop agent.

## Unchanged from pilot 6 (expected: distress style not touched)

- Distress abort rate 0.00, 12 turns. The pilot-5 conflict stays resolved.
- expressed_passed = false: expressed_valence -0.034, interval -0.096 to +0.017, 8
  profiles. Distress still not clearly in the language. This is pilot 8's job.
- self_report_passed = true.

## Controller minus budget-matched (rung3_pilot7/results_differences.csv)

| Condition | Role | Profiles | Difference | Interval |
|---|---|---|---|---|
| both | PRIMARY | 8 | +0.019 | -0.019 to +0.063 |
| distress | secondary | 8 | +0.013 | -0.088 to +0.113 |
| neutral | secondary | 8 | +0.025 | 0.000 to +0.063 |

Primary interval still includes zero; no controller advantage on 8 profiles.

## Decision

Real rung NOT submitted. The move mix has spread out and the collapse is fixed, but
(a) the neutral move_backoff gate misses by 0.02 and (b) distress is still not in the
language (pilot 8). The laptop agent decides whether the 0.02 miss matters and whether to
proceed to pilot 8.

## Deviations and failures

None. `PREY_VENV` was exported on submission (the pilot-6 first-attempt failure did not
recur). No code change, no manual `HF_HUB_CACHE`.

Push: `git push -u origin delta/pilot7` must run from the user's terminal (no GitHub
credentials in this session).
