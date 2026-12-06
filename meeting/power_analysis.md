# Power analysis sketch (draft for IRB discussion)

**Status:** a planning sketch. No human data exist. Simulator numbers come from
synthetic personas and describe the apparatus, not people.

**In plain words:** this estimates how many people a study would need so that a real
effect is unlikely to be missed. Unfamiliar terms are in
[`plain_guide.md`](plain_guide.md).

## What is being powered
The condition (push or control) by dominance interaction on the fraction of attribute
slots disclosed. Two-sided alpha 0.05, one degree of freedom, linear model, noncentral F.

## Total participants needed to detect the interaction

| Assumed interaction effect (Cohen's f²) | 80% power | 90% power |
|---|---|---|
| 0.252, the simulator's own (planted, **not** an estimate for people) | 34 | 44 |
| 0.150, "medium" | 55 | 73 |
| 0.126, half the simulator | 65 | 86 |
| 0.063, a quarter of the simulator | 127 | 169 |
| **0.020, "small" (proposed planning target)** | **395** | **528** |
| 0.010, half of small | 789 | 1056 |

## Proposed target
Plan for f² = 0.02: **395 completers for 80% power, 528 for 90%.** Allowing an assumed
15% loss to screening failures and withdrawal gives about **465 and 622 enrolled**.

The simulator's effect cannot set the target, because we planted it. Before submission,
justify the smallest effect worth detecting from published work. A small pilot can check
procedures and variance, but its effect estimate is too noisy to size the study.

## Detecting the interaction is not the same as locating the threshold
In simulation with 600 personas and f² near 0.25, the spline threshold fell within about
±0.07 of its median in 95% of studies. If uncertainty scales with 1 / √(f² × N), then at
f² = 0.02:

| Participants | Rough 95% half-width of the threshold |
|---|---|
| 395 | ±0.29 |
| 600 | ±0.24 |
| about 3,500 | ±0.10 |

Dominance here runs from -0.8 to +0.8. **This is an extrapolation, not a simulation.** At
the proposed sample size the study could show that an interaction exists but would say
little about where the sign changes. The threshold should be pre-registered as
exploratory unless the sample is far larger.

## Not covered
- **Mediation** (condition to distress to disclosure) needs its own simulation-based
  power analysis with the multilevel model.
- **Curved effects.** The table assumes a straight-line interaction test. Power for a
  spline-based test was not computed.
- **Crisis stops.** In the simulated recovery study with the stub stop active, 29% of
  push and 2% of control conversations were stopped. The stub's threshold is a
  placeholder, so these rates predict nothing about people. Differential stopping would
  weaken or distort the effect, so use intention-to-treat and plan sensitivity analyses.
- **Controller versus single agent** is a separate comparison with a separate sample.
