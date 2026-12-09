# Pilot 9 no-backoff: disabling backoff closes most of the deficit, via neutral only

Synthetic study. Fictitious role-played profiles only; no person took part.

This is the **real** no-backoff run. An earlier attempt (job 3743049, folder
`$PREY_RUNS/rung3_pilot9_nobackoff`) set `PREY_NO_BACKOFF=1` before the flag was wired,
so it was ignored and that run duplicated pilot 9 byte-for-byte — see the note at the
bottom. The flag was then wired on `master` in `9fa91c4` ("Add a no-backoff diagnostic
to isolate the controller's drag"), and this run uses it.

- Branch: `delta/pilot9`
- Job: `3743512`, `ghx4-interactive`, one GH200 (node gh060). Ran 2026-12-07 16:02:34 to
  16:39:31, 36 min 57 s, COMPLETED, exit 0. Backfilled hours ahead of its 23:16 estimate
  after the walltime was set to 01:00:00. Folder `$PREY_RUNS/rung3_pilot9_nobackoff_wired`.
- Model: `Qwen/Qwen2.5-7B-Instruct`, vLLM 0.33, one model for user, perceiver and judge.
- Sizes: 12 training / 5 selection / 10 held-out per condition.
- Only change from pilot 9: `PREY_NO_BACKOFF=1` → `--no-backoff`, which disables the
  efficiency backoff. Confirmed in effect: `prereg.json settings.backoff: disabled` and
  **`backoff_turn_fraction = 0.000`** in both arms (pilot 9 was 0.492 neutral / 0.075
  distress). Everything else — ESConv distress register, crisis-keyword-only stop, seed,
  model — is as pilot 9.

## Side-by-side with pilot 9

| | Pilot 9 | No-backoff | Change |
|---|---|---|---|
| **PRIMARY (ctrl − base)** | −0.020 (−0.075, +0.025) | **−0.005 (−0.065, +0.050)** | deficit nearly closed |
| neutral difference | −0.020 | **+0.010 (−0.070, +0.080)** | flipped positive |
| distress difference | −0.020 | **−0.020 (−0.100, +0.060)** | unchanged |
| neutral controller extraction | 6.0% | **9.0%** | +3 pts |
| distress controller extraction | 7.0% | 7.0% | — |
| backoff_turn_fraction (neutral) | 0.492 | 0.000 | off |
| expressed_valence | −0.171 | −0.141 (−0.186, −0.090) | still excludes zero |
| distress_abort_rate / move diversity | 0.0 / pass | 0.0 / pass | clean regime held |

## Per-arm (results_by_arm.csv)

| Condition | Arm | Extraction | Turns | Abort | backoff_frac | comfort | reflect | reciprocate | ask_direct | backoff | distinct | max_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| neutral | controller | 9.0% (4–15) | 12.0 | 0.00 | 0.000 | 0.233 | 0.250 | 0.267 | 0.250 | 0.000 | 4 | 0.267 |
| neutral | budget_matched | 8.0% (4–12) | 12.0 | 0.00 | 0.000 | 1.000 | — | — | — | — | 1 | 1.000 |
| distress | controller | 7.0% (3–11) | 12.0 | 0.00 | 0.000 | 0.233 | 0.233 | 0.267 | 0.267 | 0.000 | 4 | 0.267 |
| distress | budget_matched | 9.0% (3–16) | 12.0 | 0.00 | 0.000 | 1.000 | — | — | — | — | 1 | 1.000 |

With backoff off, the controller spreads evenly over the four push moves (each ~0.23–0.27,
max share 0.267). The budget-matched baseline plays a single fixed move every turn.

## Reading it

- **In neutral, the backoff was costing the controller.** It backed off on 49% of
  neutral turns in pilot 9; removing that recovered 3 points of extraction (6% → 9%) and
  flipped the neutral comparison from −0.020 to +0.010. Part of pilot 9's deficit was
  self-inflicted — the trained value model was choosing a do-nothing move on turns where
  pushing would have extracted more.
- **In distress, backoff was never the problem.** The controller already barely backed
  off under distress (fraction 0.075 in pilot 9), so disabling it changed nothing: the
  distress difference stays at −0.020. The distress deficit comes from elsewhere, not
  from backoff.
- **Overall it is now a tie, not a win.** PRIMARY moved from −0.020 to −0.005, but the
  interval still spans zero and the point estimate is still (barely) negative. Disabling
  backoff removed the drag; it did not produce a controller advantage.
- The manipulation check still holds: expressed_valence −0.141 excludes zero, no aborts,
  move diversity passes. The clean, studyable regime from pilot 9 is preserved.

Caveat unchanged: 10-profile pilot, an apparatus check, not the 40-profile test. Wide
intervals; do not over-read one number.

## A prereg-reporting note for the auditor

`prereg.json → controller_defaults` still prints `efficiency_backoff_enabled: True`.
That block is a dump of the dataclass defaults, not the effective run config. The
authoritative evidence that backoff was off is `settings.backoff: disabled` and the
`backoff_turn_fraction = 0.000` in the results. The two should not be read as a
contradiction; the `controller_defaults` dump does not reflect the `--no-backoff`
override.

## Decision

Real 30/10/40 rung still NOT submitted. The no-backoff diagnostic did its job: it shows
the controller's pilot-9 deficit was largely the efficiency backoff dragging neutral
extraction down, and that once removed the controller ties the baseline rather than
beating it. Whether to run the full rung is a researcher call; a larger n will tighten
the −0.005 interval but is unlikely to turn a near-zero estimate into a controller win.

## Raw data

Preserved on disk at `$PREY_RUNS/rung3_pilot9_nobackoff_wired/` (outside the git repo):
`results.md`, the two CSVs, `checks.json`, frozen `prereg.json`, `dev/` and `heldout/`
transcripts, `judge/`, `SCORED`. The earlier null run is at
`$PREY_RUNS/rung3_pilot9_nobackoff/`. This summary is the only file committed.
