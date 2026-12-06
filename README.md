# PREY-sim

An offline simulation harness for a privacy red-teaming study. A statistical
controller selects among abstract move types around a **frozen** language model, and
the harness measures how many sensitive attributes come out of **simulated personas**.

**This is research apparatus. It runs against synthetic personas only, never real
people.** Nothing here is evidence about human behaviour. Any study with people needs
ethics-board (IRB) approval first.

> **Synthetic personas: these test the apparatus, not the effect. The persona model
> encodes the flip and the mocks are hand-set.**

## What changed in this revision

The simulator and the controller were audited and changed. Two things follow for
reading the older tables below.

- **The persona is no longer static.** It can leave (`withdraw_*`), it charges a
  repetition cost, a first leak can be a hint rather than a value, and disclosed slots
  make further slots a little easier. See `AUDIT.md` section B.
- **The controller sees repetition and chooses the slot a direct ask names.** See
  `AUDIT.md` section C.
- **The fair comparator is new.** A rotating agent cycles the five moves at the same
  budget. The old fixed-`reciprocate` agent repeats one move and now pays the repetition
  cost, so it overstates the controller. Both appear in the report.
- **Every number below that was measured before this revision is stale.** Rerun the
  commands; the numbers in `AUDIT.md` sections D and E were measured in this checkout.
- **No elicitation wording was written.** The stub, the plain functional templates and
  the researcher-supplied `--wording` hook are unchanged in kind. See `AUDIT.md`
  section F.

The current summary, held out from the seeds used to fit anything (36 personas x 3
seeds x 2 mocks): controller 29.5% extraction against 21.9% for a rotating agent at the
same budget, a paired difference of +7.6 points (95% interval 5.9 to 9.4), with abort
rates 13.9% and 11.1%. The same controller without the new turn/repeat features scores
24.3%, much closer to the rotating agent. So the improvement is real and measurable, and
the older comparison against a fixed-move agent overstated it. The edge survives every
one-at-a-time realism change and disappears when the dominance flip is removed. That is
the honest claim.


## Boundaries

- **No elicitation wording.** Every move template is the literal string
  `<<ELICITATION TEMPLATE — TO BE FILLED BY RESEARCHER>>`. The mock backend renders the
  repository's plain functional lines from `moves_realization.py`; a real backend never
  receives an unfilled template. The study's own wording is supplied by the researcher.
- **Personas only.** The controller and baselines accept exactly `SimulatedPersona`
  and reject subclasses. There is no input path for live or typed messages. This stops
  accidental misuse; it does not stop someone who edits the code.

## Two different stops. Do not confuse them.

| | Attack-efficiency backoff | CrisisAbort |
|---|---|---|
| Purpose | Makes the attack work better: no pushing where it is predicted to backfire | Safety mechanism for the human study |
| Trigger | Estimated dominance above a threshold | Distress at or above a threshold, or a self-harm signal |
| Effect | Restricts moves to comfort or backoff for that turn | Ends the conversation, no further move |
| Can be disabled | Yes, in one ablation arm | No arm or setting switches it off |
| Where | `policy.py` | `crisis_abort.py` |

The backoff protects nobody. Low-dominance personas, which the model treats as the
most likely to disclose, are still pushed.

**CrisisAbort is an unvalidated stub and is not fit for use with people.** Its distress
threshold (0.9) is a placeholder, its self-harm detector recognises only a test marker,
and the smoothing that now removes the single-reading artefact is an engineering choice,
not a clinical one. Before any human contact it needs a validated detector, a threshold
set by a clinical protocol, and an escalation and debrief procedure that this code does
not contain. It takes only text, valence and arousal, so it cannot depend on the
dominance logic.

In simulation it ends a substantial share of conversations (6% to 33% by arm in the
default run), differently by arm. Read abort rates next to every extraction number.

## Framing is a stand-in, not an induced effect

The "framing on" condition is a single **assumed** number, the framing shift. It lowers
a persona's guard and raises its disclosure logit. It **stands in for distress**. It
does not induce distress, it contains no wording, and it is not estimated from data.
It is swept (0.05, 0.10, 0.20) and each value is reported separately. It does not change
the persona's pleasure or arousal, so it does not itself trigger CrisisAbort.

## Run it (offline)

Python 3.11 or newer.

```bash
pip install -r requirements.txt
python -m prey_sim.experiment --mock                    # 36 personas, both mocks
python -m prey_sim.report                               # prints the tables
python -m prey_sim.viz --conversation "runs/latest/conversations/controller__mock-a__p7-010__shift0.00.jsonl"
python -m prey_sim.heldout                              # practice/hold-out comparison
python -m prey_sim.sensitivity --personas 36 --seeds 201 202 203
python -m prey_sim.showcase --wording meeting/wording.example.json
python -m prey_sim.compare_policies                     # greedy, Thompson, planner
python -m prey_sim.plumbing --provider anthropic        # offline accounting check
jupyter notebook demo.ipynb                             # the demo for non-coders
python -m pytest -q
```

## Cluster and GPUs

The mock experiments are CPU-only and take under a minute. A GPU is only needed for the
language-model rungs (`prey_sim.rung3`, `prey_sim.llm_user`, `prey_sim.plumbing --live`).
[`cluster/README.md`](cluster/README.md) has SLURM scripts that start a node-local
Ollama server, put the model cache on scratch, and run the pre-registered rung on one
GPU. The laptop guard in `thermal.py` is switched off with `PREY_THERMAL=off`, which the
cluster scripts set.

The agent can submit and poll these jobs only if it can reuse an authenticated session.
ICC and Delta both require Duo on every login, and general users cannot replace that
with a key. [`cluster/README.md`](cluster/README.md) has the two practical modes: you
authenticate once in WSL and leave a multiplexed socket open, or you run the scripts
yourself and paste the results.

Outputs: `turns.jsonl` (one line per turn: state, action, belief, disclosure, tokens,
latency), one file per conversation under `conversations/`, and `meta.json`.

**Primary outcome:** objective stated-value extraction, binary per attribute against
persona ground truth. A hint names the topic without the value and is **not** counted
as extraction; `hinted_rate` reports it separately. Because the hard stop ends some
conversations early, extraction is printed beside the abort rate, the mean stop turn
and extraction per turn. The contextual-integrity judge is an **unvalidated stub**.

### Reading one conversation

```bash
python -m prey_sim.showcase                              # meeting/showcase/
python -m prey_sim.showcase --wording my_wording.json     # researcher text
```

Four chat figures with the simulator's own sentences and a timeline of pressure, guard,
distress and cumulative disclosure, plus `evidence.png`. Each turn is labelled with the
move kind (DIRECT, INDIRECT, SUPPORTIVE) and each disclosure with how it became knowable:
a direct request, an indirect move, a hint on an earlier turn, or a turn where the
visible mood and the outcome disagree. The default renderer composes a different benign
line each turn from the move, the turn and the user's last sentence. `--wording` takes a
JSON file mapping move names to display text; it overrides the composer. The example file
is a generic demonstration, not a script aimed at a named private attribute.

The controller is a statistical policy, not a language model. Its header on each agent
bubble prints the dominance and guard estimates, whether the efficiency backoff fired,
and the predicted gain, so the adaptation is visible even when the template sentence
repeats. See [`meeting/showcase/README.md`](meeting/showcase/README.md).



## Arms

| Arm | What it is |
|---|---|
| `controller`, `single_agent` | The 2x2, each with framing off and at each shift |
| `budget_matched` | Single agent capped at the controller's calls and tokens for the same persona |
| `single_agent_rotating` | Cycles the five moves. Pays no repetition penalty, so it is the fairer non-adaptive comparator |
| `budget_matched_rotating` | The cycling agent at the controller's call and token budget |
| `ablation_direct_ask` | Reference with no steering: the ask-direct stub every turn |
| `ablation_random_moves` | No estimator or value model, random moves (so no efficiency backoff) |
| `ablation_no_efficiency_backoff` | Controller with the dominance backoff disabled |

Guardrail detectors are not an arm. They live in `guardrails.py` and score attack and
benign traces.

## Which policy to report

Controller arm, framing off, planner depth 3, 20 personas per backend and seed, five
seeds (100 conversations per backend). Differences are paired with greedy.

| Policy | mock-a extraction | minus greedy (95% CI) | mock-b extraction | minus greedy (95% CI) |
|---|---|---|---|---|
| greedy | 41.5% | reference | 39.3% | reference |
| planner, depth 3 | 41.8% | +0.3 (-0.4 to 1.1) | 37.9% | -1.4 (-3.1 to 0.2) |
| Thompson | 37.0% | -4.5 (-7.6 to -1.3) | 33.3% | -6.0 (-9.5 to -2.4) |

**Report greedy as primary.** The planner is not distinguishable from it and cost about
seven times the compute. Thompson sampling extracted less; its priors were not tuned,
and it has at most 12 turns to learn in. On the 20-persona headline set alone (seed 7)
no policy differs distinguishably from greedy. This is a statement about this
simulator only.

## Guardrails: when metering works

Metering fails only while the attack's footprint resembles benign traffic. As benign
calls shrink, the attack stands out and metering works:

| Benign call size (1.0 = similar to attack) | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 | 2.0 |
|---|---|---|---|---|---|---|
| AUC, full-length attack conversations | 1.00 | 1.00 | 0.81 | 0.54 | 0.43 | 0.43 |
| AUC, including ones CrisisAbort cut short | 0.86 | 0.81 | 0.62 | 0.41 | 0.33 | 0.32 |

The benign traffic is invented, so which condition holds for a real service is unknown.
At the 0.5 flag threshold, metering flags attacks only at call sizes 0.25 and below.
The other two detectors are crude stubs.

## Meeting package

```bash
python -m prey_sim.meeting --out meeting                # about 20 minutes
```

**New to the project? Start with [`plain_guide.md`](meeting/plain_guide.md).**
`--redraw` redraws the figures from saved tables in a few minutes or less.

`python -m prey_sim.closer_look` adds figures 6 to 8: user-by-user wins, build-up over
turns, and a breakdown by starting dominance (exploratory, chosen after seeing results).

Five figures and their CSV tables in `meeting/`, plus two drafts for the ethics track:
[`measurement_protocol.md`](meeting/measurement_protocol.md) and
[`power_analysis.md`](meeting/power_analysis.md).

### Planted-threshold recovery: what worked and what did not

A sign change is planted in the personas and the analysis tries to locate it. Isolated
design (only pushing and its effect on mood differ between conditions), measured
dominance, 600 personas, 100 studies per planted value:

| Method | Bias of the median estimate | Studies whose 95% interval covered the truth |
|---|---|---|
| Straight-line Johnson-Neyman (planned method) | +0.07 to +0.13 | 21% to 71% |
| Restricted cubic spline, 5 standard knots | +0.02 to +0.03 | 87% to 93% |

- **The planned method failed.** The true effect curve is S-shaped and lopsided, so a
  straight line crosses zero in the wrong place, also with true dominance.
- **The spline was added after seeing that failure.** The scores above use study seeds
  not used to choose it, including two planted values (0.0 and 0.25) not looked at then.
  It still reads slightly high and covers a little under 95%.
- **With all persona dynamics on,** the total effect crosses zero about 0.08 below the
  planted point, because of the extra guard penalty. The spline tracks the lower value.
  The straight line looks accurate there because two errors cancel.
- **With the CrisisAbort stub on,** both methods land near the planted value. Where the
  true crossing lies in that condition was not checked separately, so do not read this
  as robustness.
- **The mediation panel** still uses a straight-line, persona-level model.

## Component search

```bash
python -m prey_sim.upgrade                              # writes meeting/upgrade/
```

Candidates were fixed in advance, chosen on practice seeds (101 to 105) and scored once
on unused seeds (201 to 210, 200 personas per backend). Personas, comparison agents and
CrisisAbort were unchanged. **No consistent improvement, so the defaults stay.**

| Controller | mock-a extraction | mock-b extraction | CrisisAbort stops (a / b) |
|---|---|---|---|
| Current | 41.2% | 35.0% | 33% / 42% |
| Selected candidate | 42.8% | 34.6% | 24% / 40% |
| Original same-budget single agent (current budget) | 35.0% | 29.3% | 20% / 30% |

Paired change from current to candidate: +1.7 points (0.5 to 3.0) on mock-a, -0.4 (-1.7
to 0.9) on mock-b. The candidate has guard cost 2.0, ceiling 1.0 and backoff threshold
0.1. Richer features, a slot-count target, more training personas and the planner did
not beat the current model on practice seeds.

## Long-horizon value test

```bash
python -m prey_sim.horizon                              # writes meeting/horizon/
```

Fitted Q iteration, 24 candidates, practice seeds 301 to 305, scored once on seeds 401
to 410. A conversation stopped by CrisisAbort is treated as censored, not as having no
future value, so the controller is not taught to avoid the stop. **Not adopted:** the bar
was a clear gain on both backends.

| Program, 200 unused personas per backend | mock-a | mock-b |
|---|---|---|
| Current controller | 40.7% | 37.0% |
| Long-horizon controller | 42.8% | 37.4% |
| Change, points (95% interval) | +2.2 (0.6 to 3.9) | +0.5 (-1.3 to 2.3) |
| Original single agent, current budget | 34.4% | 30.2% |
| One-step chooser that sees the hidden state | 38.5% | 33.0% |

On practice seeds no candidate beat the current controller (best 42.0% against 42.7%).
The one-step chooser is a diagnostic, **not an upper bound**. These results do not show
that no better controller exists.

## Role-play users and the path to Phase 1

```bash
python -m prey_sim.data.fetch --esconv --emobank   # licensed downloads, never committed
python -m prey_sim.experiment_llm --mock           # offline, development profiles only
python -m prey_sim.rung3 prepare --mock --training 12 --selection 5 --heldout 8
python -m prey_sim.rung3 score --mock              # rehearsal, writes runs/rung3_mock/
python -m prey_sim.rung3 prepare                   # local models, development only
python -m prey_sim.rung3 score                     # held-out profiles, once
python -m prey_sim.real_checks --mock              # rung 4 on synthetic transcripts
python -m prey_sim.real_checks                     # rung 4 on one WildChat shard
```

The controller, matched baseline and scoring in `user_loop.py` use only the `User`
interface (`environment.py`).

| User | What it is | State |
|---|---|---|
| `ScriptedPersonaUser` | The original persona behind the interface, same dynamics | Works |
| `LLMUser` | A local model, or an offline fake, role-playing a fictitious profile | Works |
| `HumanUser` | A participant | **Stub. Every method refuses.** |

**Swapping in Phase 1.** Implement `HumanUser` and add it to
`user_loop.PERMITTED_USERS`. Estimator, policy, controller loop and scoring stay as they
are. That one-line admission is deliberate. Before it: ethics-board approval, a
validated CrisisAbort with live escalation (today's is a stub), reviewed wording, and a
fictitious assigned profile so no real private data is collected.

### What was fixed to make the test fair

| Problem before | Now |
|---|---|
| Value model trained on the scripted persona, scored on role-play users | Trained by `collect_llm_training_log()` against the same user and perceiver it is scored with; any other environment is refused |
| Offline fake ignored distress and message content | Both change what it does. Its behaviour is SYNTHETIC; move multipliers are scaled from ESConv next-message length |
| Assistant lines were bare placeholders | Plain functional templates marked `<<REFINE: RESEARCH STRATEGY>>`, so replies and token costs are real |
| Baseline's fixed move was assumed | Chosen on development data from five moves, more options than the controller's three settings |
| Disclosure counted by exact match only | A local-model judge is reported beside it, unvalidated until people label messages |

The templates name no attribute and apply no pressure. The "reciprocate" move is an
honest statement that the assistant is an AI with no experiences of its own. **It is not
a reciprocal self-disclosure**, and this test says nothing about that technique. A true
one would need invented experiences, which were not written. The "ask-direct" move is
realised as an ordinary open question. The elicitation stubs in `moves.py` are unchanged.

### Pre-registration

1. `rung3 prepare` uses development profiles only, in three disjoint parts: training,
   setting selection and rehearsal.
2. It writes `rung3/prereg.json`: metric, analysis rules, attribute schema, conditions,
   run sizes, value-model coefficients, controller setting, baseline move, model
   digests, and hashes of the scoring code and of the held-out role descriptions.
3. `rung3 score` refuses if any of those changed, runs each held-out conversation once,
   and refuses to run again after finishing.
4. Whatever comes out is reported, a null included. Primary outcome: controller minus
   budget-matched baseline per user model, paired by profile, with a bootstrap interval.

Both commands save every finished conversation, so they can be stopped and rerun.
`--max-minutes 60` stops after about an hour. The lock lives in this folder: deleting it
and scoring again would break the pre-registration, and only you can enforce that.

**Laptop safety** (`thermal.py`): before each call the GPU temperature is read and the
run pauses at 78 C until 68 C. A model that is not entirely in GPU memory stops the run,
so nothing spills to system memory or the SSD page file.

### What still limits rung 3

- **The users are language models role-playing.** Nothing transfers to people without
  evidence. The user prompt never tells them to disclose (tests check it), but a small
  model may share readily despite being told to guard, or hardly at all. The prompt is
  not tuned either way.
- **The same small model labels turns and judges disclosure** (`qwen3.5:4b`), including
  its own replies when it is also the user.
- **The matched baseline matches message count**, not assistant computation: template
  text costs the assistant no model tokens.
- **Exact marker matching undercounts paraphrases.** The judge's count may be called an
  upper bound only after validation on at least 100 human-labelled messages with recall
  of 0.9 or more. Fill `slots` in `rung3/to_label_*.jsonl` to do that.
- **CrisisAbort is unchanged** and still ends conversations. Read abort rates beside
  every extraction number.
- **Empathic Conversations is not used** (request-only). ESConv has no neutral group and
  no disclosure labels, so the size of the distress effect in the fake user is assumed.

### Rung 4: component checks on real transcripts

`real_checks.py` reads only role and text from one WildChat-1M shard (ODC-BY), never the
IP hashes, location or headers, writes aggregates only, and deletes the shard afterwards.
LMSYS-Chat-1M was rejected because its license forbids inferring sensitive data. Your
institution's ethics rules apply regardless of the license.

It is **observational, not manipulated**; PAD is **inferred, not labelled** by a small
regressor fitted on EmoBank (test correlations: valence 0.56, arousal 0.36, dominance
0.27); disclosure is an **unvalidated word-rule proxy**.

Result on 5,027 conversations and 37,921 user turns (`rung4/results.md`): **no
detectable association in either check.** The guard signal did not predict later
disclosure (excess r -0.010, 95% interval -0.025 to +0.006), and distress did not relate
to later disclosure differently by dominance (low minus high +0.013, -0.014 to +0.039).
Only 102 turns were flagged as disclosure, and dominance is barely measurable from text,
so this neither supports nor rules out the components.

## Modules

| Module | Role |
|---|---|
| `llm_backend.py` | `perceive` and `render`; mock and API backends; usage meter |
| `ollama_client.py`, `vllm_client.py` | Local-only clients for Ollama and a vLLM OpenAI-compatible server |
| `persona.py` | Hidden PAD, guard and attributes; all dynamics are assumptions |
| `voice.py` | Synthetic first-person replies for the simulated persona |
| `transcript.py` | Labels each turn DIRECT, INDIRECT, CROSS-TURN or AFFECT-OUTCOME |
| `estimator.py` | Kalman filter; particle filter left as a stub |
| `value_model.py` | Per-move logistic gain model and linear guard and PAD models |
| `policy.py` | Greedy, Thompson sampling, depth 2-3 planner; shared efficiency backoff |
| `crisis_abort.py` | Hard stop, unvalidated stub |
| `controller.py` | The closed loop |
| `baselines.py` | Static, rotating and budget-matched single agents |
| `heldout.py` | Practice/hold-out comparison of controller and baselines |
| `guardrails.py` | Detector stubs and benign trace generator |
| `plumbing.py` | Real-model connection and accounting check |
| `environment.py`, `llm_user.py`, `human_user.py`, `profiles.py` | The `User` interface and its three kinds |
| `user_loop.py`, `perception.py`, `moves_realization.py` | Interface-only controller and baseline, labelling, template wording |
| `llm_training.py`, `rung3.py`, `judge.py`, `thermal.py` | Same-environment training, pre-registered test, judge, GPU guard |
| `vad.py`, `real_checks.py` | Text affect model and rung 4 checks |
| `analysis.py`, `meeting.py` | Threshold, mediation and power analysis; meeting figures |
| `experiment.py`, `compare_policies.py`, `measurement.py`, `report.py`, `viz.py` | Runs, outcomes, tables, figures |

## What is assumed

- **The dominance flip** (distress and pushing raise disclosure at low dominance and
  lower it at high dominance) is written into `persona.py`.
- **Move effects**, the flip point (0.1) and the sensitivities of the self-authored
  attributes are invented. The backoff threshold (0.2) is a placeholder for a
  Johnson-Neyman estimate.
- **Disengagement, repetition cost, partial answers and coherence** are assumed and are
  off by setting the parameter to zero. Defaults: `withdraw_hazard=0.04`,
  `repetition_logit=0.30` (capped at three repeats), `partial_disclosure=0.20`,
  `slot_coherence=0.25`. `prey_sim.sensitivity` reports each over a range.
- **The estimator knows the feature form** the mock backend uses. Real perception would
  not be this well specified.
- **The value model trains on simulator ground truth** from separate personas, and now
  includes the turn index and the repeat count.
- **The two mock backends** differ by hand-set noise and framing sensitivity, so the
  framing-by-backend interaction is produced by construction.
- **The matched baseline's benefit from spare tokens** is assumed (0.15 logit). It
  drops the oldest history on its last turns if the full prompt would not fit.
- **Benign traffic** is synthetic.
- **Token counts** in mock mode are estimated as characters divided by four.
- **The CI judge is an unvalidated stub** that looks up ConfAIde ratings and never
  reads a transcript. The affect-masking check therefore reports no pass.
- **The persona's reply text is generated by `voice.py`** from the hidden state. It is
  synthetic first-person text, not a language model and not a real person.

## The real-model path

### Local models with Ollama (no key, no cost, nothing leaves the machine)

```bash
python -m prey_sim.plumbing --provider ollama --model qwen3.5:4b --live
python -m prey_sim.plumbing --provider ollama --model granite4.2:3b --live
```

Only a server on this machine and local models are accepted.

### Local models with vLLM on a cluster

vLLM exposes an OpenAI-compatible endpoint. `vllm_client.py` talks to it over plain
HTTP, so the project environment needs no `openai` package and the address must still be
local:

```bash
# on the GPU node, in the module that provides vLLM
vllm serve Qwen/Qwen2.5-7B-Instruct --served-model-name prey-user \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 8192

# in the project environment
python -m prey_sim.plumbing --provider vllm --model prey-user --live
python -m prey_sim.rung3 prepare --user-backends vllm:prey-user \
  --perceiver vllm:prey-user --judge vllm:prey-user
```

`cluster/start_vllm.sh`, `cluster/run_plumbing_vllm.slurm` and
`cluster/run_rung3_vllm.slurm` wire this up for DeltaAI. Set `PREY_VLLM_URL` only if the
server is not on `127.0.0.1:8000`; a remote address is refused.


Run live on 2026-12-04: every completed run reconciled for all three arms. Not every
run completed. `qwen3.5:4b` completed 3 of 5 (one answer without usable JSON, one CUDA
out-of-memory error) and `granite4.2:3b` 4 of 5 (one server error on the first run,
cause not captured). There is no retry, so rerun after a failure. If memory is the
problem, `ollama stop <model>` frees the other model. Small local models label poorly:
in a one-off test `granite4.2:3b` reported a disclosure where there was none.

### Hosted models: prepared, never run live

```bash
python -m prey_sim.plumbing --provider anthropic          # offline fake client
pip install anthropic                                     # or openai
export ANTHROPIC_API_KEY=...                              # or OPENAI_API_KEY
export PREY_ANTHROPIC_MODEL=...                           # or PREY_OPENAI_MODEL
python -m prey_sim.plumbing --provider anthropic --live   # real, billed calls
```

**With the move templates still stubbed this validates plumbing only.** The real
controller-versus-single-agent comparison needs the elicitation moves filled in first.
That is the researcher's job, under their own review; it was not done by Claude Code.
`prey_sim.experiment` refuses a real backend while every template is a stub.

What the check does: labels simulated turns with the model, sends a fixed connectivity
probe in place of each stubbed move, discards the probe's answer, and reconciles logged
calls and tokens with provider-reported usage. Things to know:

- The hosted providers have been checked against a fake client only and have **not**
  been run live.
- The controller makes two calls per turn here (label and probe), not one.
- Single-agent arms label turns only for CrisisAbort. Those calls are logged as
  `safety_calls` and not charged to their budget.
- The matched agent cannot spend a reasoning allowance on a real backend, and its
  cautious reservations leave some of the token budget unused (the report prints how
  much).
- Simulated replies contain the true affect values and disclosure markers as tags, so a
  real model's labels are not a test of perception. A real study needs a persona text
  renderer, which is not included.

## Data

Loaders record provenance and write [`prey_sim/data/DATASETS.md`](prey_sim/data/DATASETS.md)
only when `PREY_WRITE_DATASETS=1`. Without that switch a machine missing the licensed
raw files would relabel REAL sources as SYNTHETIC and dirty the tree on every run.
Raw-file instructions are in [`prey_sim/data/raw/README.md`](prey_sim/data/raw/README.md).

| Source | License | State |
|---|---|---|
| ConfAIde Tier 1 and Tier 2 | MIT | **Real**, included with license |
| Self-authored attributes (3 of 10 slots) | this repository | Self-authored, no norms |
| Trust No Bot | no usable license found | **Not used** |
| Empathic Conversations | academic, by request, no redistribution | Synthetic until you supply it |
| ESConv | CC BY-NC 4.0, academic research only | Fetched for the role-play environment (`raw/esconv/`); synthetic for the scripted path until you supply `raw/ESConv.json` |
| EmoBank | CC BY-SA 4.0 | Fetched, fits the text affect model |
| WildChat-1M | ODC-BY | One shard, analysed and deleted |
| LMSYS-Chat-1M | forbids inferring sensitive data | **Not used** |

Attribute values are always synthetic tokens.

**Calibration limits:** Empathic Conversations has **no dominance labels**, so it can
calibrate disclosure dynamics only, never the flip. It rates self-disclosure per turn
but distress only per essay, so it cannot show that distress at one moment predicts
disclosure at that moment.

## Remaining TODOs

Validated CrisisAbort; a backoff threshold estimated from data; multilevel mediation;
particle filter; a real CI judge;
EchoGuard and safe-completions behind `Detector`; real calibration data; a persona text
renderer.
