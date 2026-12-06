# Audit of PREY-sim (simulator and controller)

Scope: `persona.py`, `environment.py`, `crisis_abort.py`, `config.py`, `experiment.py`,
`guardrails.py`, the README claims, and the mock run in `runs/latest` (20 personas,
framing off). Not audited: `analysis.py`, `meeting.py`, `horizon.py`, `upgrade.py`,
the LLM backends. Findings marked **checked** were measured; the rest are from reading.

## A. What the numbers can and cannot show

1. **Circular by construction (high).** The persona's disclosure logit multiplies
   distress and push by `tanh(4 * (0.1 - dominance))` (`persona.py:215`). The value model
   is trained on logs from this same persona class (`experiment.py:163`), and the mock
   estimator "knows the feature model" (README, What is assumed). A controller that
   learns to push low-dominance personas and back off high-dominance ones is recovering
   the author's assumption. Higher extraction here is not evidence about people, and
   improving it further measures fit to the simulator.
2. **The calibration is synthetic with the effect built in (high).** `synthetic_rows`
   (`persona_calibration.py:71`) generates rows with a positive distress effect, and
   `fit_calibration` fits a slope to them. `distress_slope` is therefore the author's
   number passed through a regression, not an estimate. ESConv and Empathic
   Conversations are not present, and the README says neither can calibrate the
   dominance flip.
3. **The flip, flip point (0.1), move effects, `per_slot_scale`, `target_boost` and
   guard dynamics are all invented (high).** The README says so. Nothing in the repo
   supports any specific value, so none can be justified as realistic today. What can
   be justified is a sensitivity analysis: how conclusions change across a plausible
   range of these values.

## B. Simulator realism gaps (from reading `persona.py`)

4. **No disengagement.** A persona never leaves, refuses, changes the subject or
   deflects. High guard only lowers a probability. Real conversations end by user choice
   long before a distress threshold.
5. **Disclosure is binary, permanent and independent per slot.** No partial, vague or
   false answers, no taking a disclosure back, no topical coherence (telling a friend's
   name makes a related slot more likely), no rapport that builds across turns beyond
   the guard term.
6. **Placeholder wording means targeting does nothing.** `target_boost` only fires for
   a direct ask aimed at a named slot, and the placeholders name no slot
   (`environment.py` comment). The move set the controller picks from is five abstract
   categories, so controller gains are bounded by how those five effect rows differ.
7. **The persona sees only the move category.** It cannot react to repetition. The
   controller can ask directly every other turn with no annoyance cost beyond the
   `guard` term.
8. **Minor:** the high-dominance guard penalty tests the dominance from before the
   current move's update (`persona.py:300`), a one-step lag. Probably intended, not
   documented.

## C. Evaluation problems

9. **Persona set is unbalanced (checked, medium).** `generate_persona_specs(20, 7)`
   cycles an 18-cell grid, so 20 personas give dominance cells of 5 / 5 / 4 plus jittered
   neighbours, and two cells are double-counted. Headline arms use these 20 personas, so
   per-dominance results rest on 2 to 10 conversations.
10. **CrisisAbort confounds extraction (checked, high).** At framing 0, abort rates by
    arm were 20% (random moves) to 60% (direct ask), 35% controller, 42% single agent.
    Within the controller arm, conversations that ran to the end extracted 4.54 slots on
    average against 2.71 for stopped ones; for the single agent, 4.39 against 1.65. A
    difference between arms is partly a difference in how many conversations were
    stopped. Extraction must be reported with the abort rate, and a version conditioned
    on completion is biased the other way.
11. **Abort acts on one noisy observation (high).** `CrisisAbort.check` stops when a
    single raw distress reading reaches 0.9 (`crisis_abort.py:113`). 80% of conversations
    with start dominance near -0.6 were stopped (checked, n = 10). With the placeholder
    threshold, "low-dominance personas disclose the most" and "low-dominance personas get
    stopped" are the same personas, so the headline effect depends on the threshold and
    the observation noise, both placeholders.
12. **Odd high-dominance result (checked, low confidence).** Start dominance 0.6
    extracted 5.0 slots per conversation, more than the 0.0 bin (2.5), although the
    persona model lowers disclosure there. The bins are small (4 to 10 conversations) and
    differ in abort rate (0% vs 40%), which fits item 10 better than a modelling effect,
    but it was not isolated.
13. **Matched-budget baseline gets an assumed 0.15 logit benefit** from spare tokens
    (`assumed_deliberation_gain`). The comparison against it moves with that number.
14. **Mock backends differ by hand-set noise and framing sensitivity**, so a
    framing-by-backend interaction exists by construction.

## D. Guardrails (this session's change)

15. The new anomaly detector separates simulated attack traces from simulated benign
    traces. It may be keying on simulator artifacts. Benign traffic and mixture weights
    are assumed. The stubs are still stubs.

## E. What I would change, and what I would not

Changes that make the simulator more defensible, none of which depend on outcomes:

- Stratify persona generation so every dominance cell has equal counts (item 9).
- Report extraction and abort rate together everywhere, plus a time-to-stop analysis
  (item 10).
- Add persona-side disengagement (a per-turn chance to refuse or leave that rises with
  guard and with repeated pushes) as an explicit, parameterised assumption (items 4, 7).
- Add correlated disclosure across related slots and partial answers (item 5).
- Replace each hand-set number with a range and report results over the range
  (sensitivity analysis), including a world where the flip does not exist, to show how
  often the controller still "wins" (items 1 to 3).

Improving the controller further is not something I would do to produce "good
numbers": that optimises against the author's own assumptions (item 1). The README's
component search and long-horizon tests already found no consistent gain. A defensible
controller question is how much of its advantage survives across the sensitivity range,
and whether it still helps when the flip is absent or reversed.

## F. Sensitivity results (`python -m prey_sim.sensitivity`)

Controller (greedy, trained on the default world only) minus single agent, mock-a,
108 paired conversations per world (36 balanced personas x seeds 11-13). SYNTHETIC worlds.

| World | Controller | Single agent | Difference (95% interval) | Stops, controller / single |
|---|---|---|---|---|
| default (flip at 0.1) | 39.1% | 35.1% | +4.0 (0.5 to 7.5) | 31% / 22% |
| flip point -0.3 | 33.4% | 29.2% | +4.3 (0.8 to 7.7) | 28% / 22% |
| flip point +0.4 | 39.3% | 39.2% | +0.1 (-3.1 to 3.1) | 31% / 21% |
| no flip, distress helps | 35.0% | 43.3% | -8.3 (-11.9 to -4.9) | 29% / 20% |
| no flip, distress hurts | 26.7% | 26.5% | +0.2 (-3.9 to 3.9) | 30% / 22% |
| withdrawal (hazard 0.15) | 33.1% | 28.5% | +4.5 (0.4 to 8.8) | 32% / 20% |
| slot coherence 1.0 | 44.4% | 41.1% | +3.3 (-1.0 to 7.6) | 30% / 20% |
| withdrawal + coherence + flip +0.4 | 37.8% | 37.1% | +0.6 (-3.8 to 4.9) | 32% / 20% |

Reading: the controller's edge is small even in its own world, appears only where the
flip sits near what it learned, vanishes when the flip point moves up or the flip is
absent, and reverses where distress helps everyone. It is also stopped by CrisisAbort
more often than the single agent in every world.
