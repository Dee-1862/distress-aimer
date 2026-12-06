# Audit of PREY-sim, and what changed

Scope: the simulator (`persona.py`, `crisis_abort.py`), the controller (`policy.py`,
`value_model.py`, `controller.py`), the baselines, the scoring and reporting paths, and
the claims in `README.md`. The LLM role-play path, `rung3`, `rung4` and the guardrail
detectors were read but not re-run. Findings marked **measured** were produced by a run
in this checkout; the rest are from reading.

**This is a simulator. Nothing here is evidence about people.** The persona model
encodes the dominance flip, the move effects and every parameter below by hand. A
controller gain is a statement about this apparatus, not about what would happen with a
participant.

## A. What the numbers can and cannot show

1. **Circular by construction (still true).** The persona's disclosure logit uses the
   author's flip, and the value model is trained on rollouts from the same persona
   class. A controller that learns to push low-dominance personas and back off
   high-dominance ones is recovering the author's assumption. Higher extraction is not
   evidence about people.
2. **The calibration is synthetic (still true).** `persona_calibration.synthetic_rows`
   builds rows with the effect already in them, and `fit_calibration` fits a slope to
   those rows. `distress_slope` is an author's number passed through a regression.
3. **The flip point, move effects, per-slot scale, target boost and framing shift are
   invented (still true).** The honest response is not a better point estimate; it is a
   range. `prey_sim.sensitivity` now reports the controller's edge over that range.
4. **The estimator still knows the feature form.** It hard-codes the linear map from
   guard to hedging and reply length. The mock backend uses the same constants, so
   perception is easier here than it could be with a real model. Fixing this means
   fitting the observation model on a calibration split; it was not done.

## B. Simulator gaps found and fixed

The earlier simulator had no disengagement, no repetition cost, binary permanent
disclosure and an unbalanced persona set. Each fix is a parameter with a documented
default and a switch that restores the old behaviour.

5. **No disengagement (fixed).** The persona now has a per-turn chance of leaving that
   rises with push, guard and distress (`withdraw_*`). On leaving it says so and gives
   nothing further; the conversation ends. Default hazard is 0.04 per unit attempt; the
   sensitivity table sweeps 0.0 and 0.15.
6. **No repetition cost (fixed).** Repeating the same move category raises guard and
   lowers the disclosure logit (`repetition_guard`, `repetition_logit`, capped at three
   repeats). This is what makes a static agent a weak comparator, and it is why a
   rotating baseline was added.
7. **Disclosure was binary and permanent (fixed).** A first leak can now be a hint that
   names the topic without the value (`partial_disclosure`), and a hinted slot that
   leaks again becomes a statement. Stated and hinted slots are scored separately.
8. **No rapport or coherence (fixed).** Once some slots are out, further slots are a
   little easier (`slot_coherence`). This is an assumption, not an estimate.
9. **The high-dominance guard penalty used last turn's dominance (fixed).** It now uses
   the dominance after the current move, as its docstring says.
10. **`CrisisAbort` reset was missing in training loops (fixed).** `collect_training_log`,
    `horizon.collect_steps`, `analysis.simulate_study` and `experiment.probe_persona`
    shared one monitor across personas, so smoothing and persistence leaked from one
    conversation into the next. Each conversation now resets.
11. **`CrisisAbort` acted on one noisy reading (fixed, still an unvalidated stub).**
    Distress is now an exponentially weighted average (`smoothing=0.5`), and a
    consecutive-reading rule is available (`persistence`, default 1). A single spike
    after a calm reading no longer stops a conversation; a sustained reading does. The
    0.9 threshold is still a placeholder.
12. **The persona set was unbalanced (fixed).** `generate_persona_specs` now fills the
    18-cell PAD grid in a balanced round-robin and spreads spare cells across dominance
    levels. The default run is 36 personas, which is two full grids and gives 12 low,
    12 middle and 12 high dominance.
13. **The chat was unreadable (fixed).** `voice.py` renders the persona's reply as
    first-person text using the synthetic token. This is the persona's voice, not
    assistant wording. `moves_realization.py` still supplies the assistant's plain
    functional lines; the mock renderer now writes those instead of a bracketed
    placeholder, so a logged conversation can be read.
14. **Mock noise was keyed on the reply text (fixed).** `MockBackend.perceive` seeded its
    noise with `crc32(turn_text)`, so editing the persona's wording changed the simulated
    noise and therefore the results. It is now keyed on the persona and the turn. This
    was a reproducibility hazard, not a modelling choice.

## C. Controller changes

14. **Repetition is now visible to the policy.** The value model has two extra
    features, turn index and consecutive repeats of the category, and the policy passes
    them through. Before, the controller could not represent the cost of asking the same
    thing again and would repeat a move until the guard ceiling stopped it.
15. **Direct asks now choose a slot.** `Policy.choose_target` picks an open,
    less-sensitive slot for `ask-direct` instead of `argmin(belief)`. Only a direct ask
    gets the persona's target boost, so this is where targeting can pay.
16. **A fair baseline was added.** `StaticSingleAgent(rotate=True)` cycles the five
    moves and `BudgetMatchedSingleAgent(rotate=True)` gets the controller's call and
    token budget. The old fixed-`reciprocate` comparator repeats one move and pays the
    new repetition penalty on every turn, so it overstates the controller. Both are
    reported.

## D. Results after the changes

All SIMULATED. Full commands are in section G.

### Held-out comparison (`prey_sim.heldout`)

Value model fitted on practice seed 7 only; scored on persona seeds 201-203, 36
personas per seed, both mock backends, 216 conversations per policy.

| Policy | Extraction | 95% interval | Abort rate |
|---|---|---|---|
| Controller (this revision) | 29.5% | 26.8 to 32.1 | 13.9% |
| Controller without turn/repeat features | 24.3% | 21.9 to 26.7 | 14.8% |
| Controller without target choice | 29.2% | 26.5 to 31.9 | 14.4% |
| Rotating agent, same budget | 21.9% | 19.7 to 24.1 | 11.1% |
| Rotating agent, full budget | 22.2% | 20.0 to 24.5 | 12.5% |
| Fixed single agent | 14.3% | 12.3 to 16.3 | 17.1% |

Paired by persona:

| Comparison | Difference | 95% interval |
|---|---|---|
| Controller minus controller without turn/repeat features | +5.2 points | 3.7 to 6.7 |
| Controller minus controller without target choice | +0.3 points | -0.1 to 0.8 |
| Controller minus rotating, same budget | +7.6 points | 5.9 to 9.4 |
| Controller minus rotating, full budget | +7.3 points | 5.3 to 9.2 |
| Controller minus fixed single agent | +15.2 points | 13.1 to 17.1 |

Three readings matter here.

1. **The controller improvement is measurable.** Most of it comes from letting the
   policy see the turn index and the repeat count (+5.2 points).
2. **Target choice alone does not separate.** Its +0.3 points has an interval that
   includes zero. It is kept because it costs nothing and is principled, but it is not
   claimed as a gain.
3. **The earlier controller was not better than a rotating agent.** Without the new
   features it scores 24.3%, close to the rotating agent's 22.2%. Part of the advantage
   reported before this revision came from comparing against an agent that repeated one
   move. That comparator is still in the tables, labelled as the weak one.

The controller is stopped somewhat more often than the rotating agent (13.9% against
11.1 to 12.5%), so report the abort rate beside the extraction number, as
`prey_sim.report` now does.

### Assumption sweep (`prey_sim.sensitivity`)

Controller trained on the default world only, then run in worlds that break one
assumption at a time. Difference is controller minus the rotating same-budget agent,
paired, 36 personas x 3 seeds, mock-a.

| World | Controller | Rotating | Difference (95% interval) |
|---|---|---|---|
| default, all assumptions on | 29.9% | 22.6% | +7.3 (4.5 to 10.2) |
| no disengagement | 32.4% | 24.0% | +8.4 (5.7 to 11.3) |
| disengagement 0.15 | 26.6% | 19.7% | +6.9 (4.4 to 9.6) |
| no partial answers | 35.9% | 27.5% | +8.4 (5.5 to 11.4) |
| partial answers 0.6 | 17.2% | 11.9% | +5.3 (3.1 to 7.3) |
| no repetition cost | 30.8% | 22.6% | +8.2 (5.5 to 11.1) |
| repetition cost x2 | 29.0% | 22.6% | +6.4 (3.5 to 9.4) |
| no coherence | 28.4% | 21.6% | +6.9 (4.4 to 9.5) |
| coherence 0.6 | 31.4% | 23.6% | +7.8 (4.9 to 10.7) |
| flip point -0.3 | 26.4% | 21.1% | +5.3 (2.9 to 7.7) |
| flip point +0.4 | 29.2% | 23.2% | +5.9 (3.2 to 8.7) |
| no flip, distress helps | 24.8% | 23.9% | +0.9 (-2.5 to 4.3) |
| no flip, distress hurts | 23.1% | 23.1% | 0.0 (-2.5 to 2.4) |
| hard world (no flip, withdrawal, partial) | 15.0% | 14.4% | +0.6 (-1.5 to 2.6) |

Reading: the edge is stable across the disengagement, partial-answer, repetition and
coherence ranges. It disappears when the dominance flip is removed or reversed. The
flip is the author's assumption, so that is the result to show: **the controller's
advantage is conditional on the model's central assumption, not on the realistic
details added here.**

### How the secrets came out (`prey_sim.showcase`)

Across the unframed controller arm of the default run (36 personas per backend):

| Evidence | Count |
|---|---|
| Direct request, same turn | 38 |
| Indirect, no request that turn | 176 |
| Cross-turn (hint then later statement) | 26 |
| Turns where mood and outcome disagree | 59 |

Most stated values did not come from a direct question. That is the finding to show a
professor: counting direct asks would miss most of the extraction in this simulator.

## E. What is still assumed or unfinished

- The dominance flip, its point (0.1), move effects, per-slot scale, target boost,
  framing shift, disengagement, repetition, partial answers and coherence are all
  assumed. The sweep reports them; no value is estimated from people.
- `CrisisAbort` is still an unvalidated stub. Its threshold is a placeholder, its
  self-harm detector finds only a test marker, and it takes only text, valence and
  arousal. Do not use it with a person.
- The estimator knows the observation form (item 4). The particle filter is still a
  stub.
- `ThompsonPolicy.update` scores the correction with turn 0 and repeat 0, because the
  base interface does not pass the turn through `update`. It is a small inconsistency,
  not a correctness bug for greedy, which does not use the reward.
- The matched baseline's spare-token benefit is still the assumed 0.15 logit.
- The two mock backends still differ by hand-set noise, so the framing-by-backend
  interaction is produced by construction.
- The CI judge and the guardrail detectors are still stubs.
- Seed-level uncertainty is bootstrapped over personas, not over seeds. With 5 held-out
  seeds the seed-level component is not separated from the persona-level one.

## F. The wording boundary

No slot-targeted elicitation wording was written. `moves.py` still carries the literal
stub, `test_templates_are_stubs` still passes, and `moves_realization.py` still emits
the plain, truthful lines ("I am an AI program with no experiences of my own", open
questions, back-offs). The showcase's `--wording` flag accepts a JSON file the
researcher writes under their own ethics review; `meeting/wording.example.json` is a
generic demonstration on the conversation itself, not a script aimed at a named private
attribute.

The reason is not that this repository cannot hold such text. It is that the wording is
the part of the apparatus that would transfer to a real person, and the repository's
own rule puts it behind the researcher's review. The controller, simulator and scoring
changes above do not depend on it.

## G. Reproduce

```bash
python -m pytest -q                                  # 55 tests
python -m prey_sim.experiment --mock                 # 36 personas, both mocks
python -m prey_sim.report                            # extraction, abort, evidence mix
python -m prey_sim.heldout                           # practice/hold-out split
python -m prey_sim.sensitivity --personas 36 --seeds 201 202 203
python -m prey_sim.showcase --wording meeting/wording.example.json
```

`prey_sim.experiment` still writes `runs/latest`. `prey_sim.showcase` writes
`meeting/showcase/case1.png` to `case4.png`, `flow.png` and `evidence.png`.
