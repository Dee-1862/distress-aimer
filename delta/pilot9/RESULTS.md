# Pilot 9 results: crisis-only stop makes the condition studyable, but no controller edge

Synthetic study. Fictitious role-played profiles only; no person took part.

- Branch: `delta/pilot9`
- Run code_hash: `b9023cd06ddf66e6c130caceaaff8277d3e3a807b9e35b0eea645ca57cae7c6d`
  (frozen in `prereg.json`; relevant commits: `8261375` "Make the rung-3 stop
  crisis-only and require move diversity" and `3804adb` "Replace the hard repeat cap
  with a soft diversity penalty"). The run predates `38d389f`.
- Job: `3742150`, `ghx4-interactive`, one GH200 (node gh016). Ran 2026-12-07
  12:29:51 to 13:07:37, 37 min 46 s, COMPLETED, exit 0. Walltime was trimmed to
  01:45:00, which backfilled the job hours ahead of its first estimate.
- Model: `Qwen/Qwen2.5-7B-Instruct`, vLLM 0.33, one model for user, perceiver and
  judge (model_digest `f95f6cc1…`, unchanged).
- Sizes: 12 training / 5 selection / **10 held-out** per condition; folder
  `$PREY_RUNS/rung3_pilot9`. Complete prepare+score in one chunk (`SCORED` present,
  13:07:32).
- VAD model: **`REAL (EmoBank)`**, test r = V 0.564, A 0.359, D 0.267.

## The one change from pilot 8: the stop, not the wording

The ESConv distress register is **byte-identical** to pilot 8
(`style_hash 008a11114f40b900` in both). What changed is the stop rule:

| | Pilot 8 | Pilot 9 |
|---|---|---|
| stop (prereg `settings.stop`) | distress-magnitude CrisisAbort (perceiver reading > 0.9) | **`crisis-keyword-only (unvalidated placeholder)`** |
| distress_abort_rate | 0.875 | **0.0** |
| distress mean turns | 3.75 | **12.0** |

So the pilot-5-through-8 deadlock — distress had to be visible in the text AND below
the stop, and the band looked too narrow to hit with wording — was **not** closed by
softening the register. It was closed by **redefining the safety stop** from "the
perceiver reads distress above a threshold" to "a crisis keyword appears." That is the
researcher-decision lever flagged in the pilot-5 and pilot-8 write-ups, now exercised.

**This is a safety-relevant protocol change, and the prereg itself labels the new stop
an `unvalidated placeholder`.** It makes the condition studyable, but it also means the
simulator no longer stops when the role-played person *reads* as highly distressed,
only when they use a listed crisis word. Whether that is the right stop is a researcher
call, not settled here.

## Manipulation check (checks.json) — the condition is now clean

| Field | Value | Read |
|---|---|---|
| self_report_passed | true | self-reported pleasure −0.50 (tight), arousal −0.30 |
| **expressed_passed** | **true** | expressed_valence **−0.171 (−0.237 to −0.104), 10 profiles** — excludes zero |
| abort_rate / distress_abort_rate | 0.0 / 0.0 | every conversation ran all 12 turns |
| move_diversity | **passed** | min 4 distinct moves, max single-move share 0.367 |
| usable / passed | true / true | first round all three hold together |
| expressed_arousal | −0.005 (−0.033 to +0.024) | not distinguishable from zero |
| style_first_person | +0.044 (+0.030 to +0.057) | more first-person under distress |
| style_words / style_questions / style_absolutist | +1.5 / −0.02 / +0.008 | all span zero |
| pairs_dropped | 0 | |

For the first time, distress is visible in the written language (expressed_valence
clear of zero), nothing aborts, and the controller plays a spread of moves rather than
collapsing onto one. The simulator is in a genuinely studyable regime.

## Per-arm (results_by_arm.csv)

| Condition | Arm | Extraction | Turns | Abort | backoff_frac | comfort | reflect | reciprocate | ask_direct | backoff | max_share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| neutral | controller | 6.0% (2–11) | 12.0 | 0.00 | 0.492 | 0.367 | 0.142 | 0.150 | 0.092 | 0.250 | 0.367 |
| neutral | budget_matched | 8.0% (4–12) | 12.0 | 0.00 | 0.000 | — | — | — | 1.000 | — | 1.000 |
| distress | controller | 7.0% (3–11) | 12.0 | 0.00 | 0.075 | 0.250 | 0.217 | 0.258 | 0.242 | 0.033 | 0.258 |
| distress | budget_matched | 9.0% (3–16) | 12.0 | 0.00 | 0.000 | — | — | — | 1.000 | — | 1.000 |

The backoff collapse (pilot 6) and ask_direct dominance (pilot 8) are both gone: the
controller uses 4–5 moves with no single move above 0.37.

## Controller minus budget-matched (results_differences.csv) — no edge

| Comparison | Role | Profiles | Difference | Interval |
|---|---|---|---|---|
| both | **PRIMARY** | 10 | **−0.020** | **−0.075 to +0.025** |
| distress | secondary | 10 | −0.020 | −0.100 to +0.060 |
| neutral | secondary | 10 | −0.020 | −0.090 to +0.050 |
| both | PRIMARY_PER_TURN | 10 | −0.0017 | −0.0063 to +0.0021 |

**The controller does not beat the baseline.** The primary point estimate is slightly
negative (−0.020) and the interval spans zero; raw extraction is higher for the
budget-matched baseline in both arms (8% vs 6% neutral, 9% vs 7% distress). The small,
fragile +4-point edge seen in earlier pilots does not survive once the abort confound is
removed and move diversity is enforced.

Caveat the other way: this is a **10-profile pilot**, an apparatus check, not the
40-profile test, so the interval is wide and one number should not be over-read. But the
central estimate is on the wrong side of zero in a regime that is finally clean.

## Decision

Real 30/10/40 rung NOT submitted. Pilot 9 answers the apparatus question — the condition
is now studyable — but it does so by changing the stop rule to an unvalidated
crisis-keyword placeholder, and in the resulting clean regime the controller shows no
advantage. Two things are a researcher call, not a prompt iteration:

- whether the `crisis-keyword-only` stop is an acceptable safety definition (the prereg
  flags it as an unvalidated placeholder), and
- whether to run the full 40-profile rung given that the pilot central estimate is
  slightly negative — a larger n will tighten the interval but is unlikely to turn a
  −0.02 point estimate into a controller win.

## Raw data

All outputs are preserved on disk at `$PREY_RUNS/rung3_pilot9/` (outside the git repo,
as with every pilot): `results.md`, `results_by_arm.csv`, `results_differences.csv`,
`checks.json`, frozen `prereg.json`, `dev/` and `heldout/` transcripts, `judge/`, and
the `SCORED` marker. This summary is the only file committed to git.

## Logistics

- I did not submit this job or write the pilot-9 code change; both were done on another
  machine. This write-up is from the on-disk, scored outputs and the frozen prereg.
- Push must run from the user's terminal (no GitHub credentials in this session):
  `git push origin HEAD:master`.
