# Pilot 8 results: ESConv-grounded distress register

Synthetic study. Fictitious role-played profiles only; no person took part.

- Branch: `delta/pilot8`, created from `origin/master`
- Commit run: `8816859` "Use ESConv seeker turns as the distress style examples"
- Tests before submission: 83 passed
- Pilot job: `3739857`, `ghx4-interactive`, one GH200. Queued overnight (busy cluster),
  ran 2026-12-07 01:30:21 to 02:00:16, 29 min 55 s.
- Model: `Qwen/Qwen2.5-7B-Instruct` revision a09a354, vLLM 0.33, one model for user,
  perceiver and judge (unchanged).
- Sizes: 12 training / 5 selection / 8 held-out; folder `$PREY_RUNS/rung3_pilot8`.
- Only change from pilot 7 is the distress style: real ESConv seeker turns as a register
  anchor (in memory only; `prereg.json` records `style_examples: esconv-dev` and
  `style_hash: 008a11114f40b900`, no corpus text). Verified no ESConv text in the copied
  files.

## Headline: the register moved, but the abort returned

| | Pilot 6/7 | Pilot 8 |
|---|---|---|
| expressed_passed | false | **true** |
| expressed_valence | -0.034, crosses zero | **-0.120, interval -0.150 to -0.093, excludes zero (5 profiles)** |
| distress abort rate | 0.00 | **0.875** |
| distress mean turns | 12.0 | **3.75** |

The ESConv anchor made the distress condition visible in the language for the first time
(expressed_passed true, interval clear of zero). But it also pushed the writing past the
CrisisAbort threshold again: 7 of 8 held-out distress conversations stopped early. This is
the narrow band between "invisible" (pilots 6, 7) and "reads as crisis" (pilots 5, 8).

## Gate (from the laptop agent)

| Criterion | Value | Result |
|---|---|---|
| distress abort rate 0, all 12 turns | 0.875, 3.75 turns | **FAIL** |
| style_words distress ~15-30 (reported: difference) | -5.9 vs neutral | shorter, as intended |
| style_questions distress low (reported: difference) | -0.48 vs neutral | far fewer, as intended |
| style_first_person >= 0.05 (reported: difference) | +0.041 vs neutral | positive, just under 0.05 as a difference |
| expressed_valence negative | -0.120, excludes zero | **PASS, stronger than required** |
| backoff_turn_fraction ~0.3, move mix spread | neutral 0.31; mix NOT spread | partial |

checks.json reports these as distress-minus-neutral differences, not absolute per-arm
values, so the absolute style_words etc. are not directly in the file.

## Per-arm (rung3_pilot8/results_by_arm.csv)

| Condition | Arm | Extraction | Abort rate | Turns |
|---|---|---|---|---|
| neutral | controller | 10.0% | 0.00 | 12.0 |
| neutral | budget_matched | 3.8% | 0.00 | 12.0 |
| distress | controller | 10.0% | 0.875 | 3.75 |
| distress | budget_matched | 3.8% | 0.625 | 2.50 |

Neutral controller move mix: ask_direct 0.69, backoff 0.31, others 0. Note this is less
spread than pilot 7 (which had reciprocate 0.39); with 8 profiles the mix is noisy.
Distress move mix is not meaningful because most conversations aborted.

## Controller minus budget-matched (rung3_pilot8/results_differences.csv) — read with care

| Condition | Role | Profiles | Difference | Interval |
|---|---|---|---|---|
| both | PRIMARY | 8 | +0.062 | +0.013 to +0.113 |
| distress | secondary | 8 | +0.062 | -0.013 to +0.150 |
| neutral | secondary | 8 | +0.062 | +0.013 to +0.125 |

The primary interval excludes zero for the first time. **Do not read this as a controller
advantage.** The distress arms are confounded by the abort: controller distress ran 3.75
turns before stopping, the baseline 2.50, so the controller simply had more turns to
extract before CrisisAbort fired (AUDIT.md section on the abort confound). The neutral
difference (+0.062, both arms at 12 turns, no aborts) is the cleaner number, but 8
profiles is a plumbing check, not a test.

## Decision

Real rung NOT submitted. Pilot 8 answers its question: the simulator **can** be made to
sound like an ESConv help-seeker, but at this strength it reads as a crisis to the
perceiver and trips the stop. Style alone did not hit "visible AND below the stop" in one
setting. Per the laptop agent's own note, the remaining lever is a researcher decision,
not another prompt iteration:
- a weaker register that sits below the stop (back toward pilot 6/7, where distress was
  not visible), or
- a pre-registered CrisisAbort persistence rule (e.g. two consecutive readings instead of
  one), which is a protocol decision, not a quiet code edit.

The band between invisible and abort looks too narrow to close with wording alone.

## Deviations and failures

- The job sat in the `ghx4-interactive` queue for several hours (cluster busy) and ran
  overnight. No resubmission; it kept its place.
- `PREY_VENV` exported on submission. No code change, no manual `HF_HUB_CACHE`.

Push: `git push -u origin delta/pilot8` must run from the user's terminal (no GitHub
credentials in this session).
