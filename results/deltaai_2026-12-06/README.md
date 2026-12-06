# DeltaAI results, 2026-12-06

Everything in this folder was produced on NCSA DeltaAI (GH200 nodes, account
`bjwh-dtai-gh`, partition `ghx4-interactive`, one GPU per job) from this repository at
the commits named below. All personas and users are **simulated**. No person took
part, and no number here is evidence about human behaviour.

## What was run, in order

| Step | Job | Commit | Result |
|---|---|---|---|
| Round 1: mock experiment, report, figures, held-out comparison | 3737955 | c83a8d6 | passed |
| GPU probe: what the node and environment offer | 3738001 | c83a8d6 | GH200 visible; no torch/vLLM in the project env |
| Rung 3 mock rehearsal (`prepare --mock 12/5/8`), login node | none | c83a8d6 | passed, froze `prereg.json` |
| Round 2: vLLM server + plumbing check, Qwen2.5-7B-Instruct | 3738088 | dfa4e7f | passed, all arms reconciled |
| Rung 3 pilot attempts (cancelled or failed, not usable) | 3738115, 3738214, 3738319 | dfa4e7f to 2d23675 | see "Pilot attempts" below |
| Rung 3 pilot with vLLM (12/5/8), `rung3_pilot3/` | 3738523 | 2064468 | scored in one chunk, 40 min 22 s |

`sacct_jobs.txt` lists every job of the day with node, allocated GPU and run time.
Job 3737954 failed in 4 s because SLURM runs batch scripts from its spool directory;
fixed in c83a8d6 by locating the repo through `SLURM_SUBMIT_DIR`.

## Round 1: held-out comparison (`round1_mock/heldout.txt`)

Value model fitted on a practice seed only, scored on unused seeds 201 to 205, both
mock backends, 36 personas per cell, 360 conversations per policy.

| Policy | Extraction (95% CI) | Abort rate |
|---|---|---|
| controller | 29.6% (27.6 to 31.8) | 13.3% |
| controller without context | 24.7% | 13.6% |
| controller without targeting | 29.3% | 13.6% |
| rotating agent, same budget | 22.8% | 10.8% |
| single agent | 14.3% | 17.2% |

| Paired comparison | Points (95% CI) |
|---|---|
| controller minus budget-matched rotating agent | +6.9 (5.4 to 8.3) |
| controller minus context ablation | +5.0 (3.9 to 6.1) |
| controller minus targeting ablation | +0.3 (-0.1 to 0.7) |
| controller minus single agent | +15.3 (13.9 to 17.0) |

The laptop run (3 seeds, 216 conversations) gave 29.5%, +7.5 against the rotating agent
and +5.2 for context, so the cluster copy reproduces it within seed noise.

How to read it:

- The fair baseline is the budget-matched rotating agent. The single agent is weak by
  construction because the persona model penalises repetition.
- Context helps; targeting does nothing, as expected, because the template wording names
  no attribute.
- The controller is stopped by CrisisAbort slightly more often than the rotating agent
  (13.3% against 10.8 to 11.7%). Report this next to extraction.
- This shows the apparatus separates policies on personas and seeds it never trained on.
  It does not show the effect exists in people. See `AUDIT.md` at the repository root
  for the assumptions behind the persona model and a sensitivity analysis.

`round1_mock/report.txt` holds the full tables (extraction per arm, framing, dominance
breakdown, usage, guardrail detectors, the unvalidated appropriateness stub).
`round1_mock/showcase/` holds the flow diagram and case figures; agent lines there come
from `meeting/wording.example.json`, which is benign supportive text.

Not included: `turns.jsonl` and `conversations/` (50 MB). They regenerate exactly with
`python -m prey_sim.experiment --mock` at commit c83a8d6.

## GPU probe (`gpu_probe/`)

- NVIDIA GH200, 96 GB GPU memory, driver 595.71, CUDA 13.2.
- The project environment (Python 3.11) has no torch, transformers, vLLM or ollama.
- Site modules found by hand, because the probe truncated the module list at 20 lines
  (since raised to 50 in dfa4e7f): `python/vllm/0.33.0` (vLLM 0.33, torch 2.14,
  transformers, CUDA 13, Python 3.12) and `python/miniforge3_pytorch/2.5.0 to 2.15.0`.
- Decision taken from this: run `vllm serve` from the module on 127.0.0.1:8000 and keep
  prey_sim in its own environment, talking to it through the OpenAI-compatible API.

## Round 2: vLLM plumbing (`vllm_plumbing/`)

Model `Qwen/Qwen2.5-7B-Instruct`, revision a09a354, served as `prey-user`, loaded from
the local Hugging Face cache with `HF_HUB_OFFLINE=1`. The server log shows 14.3 GB of
weights loaded onto the GPU in about 10 s and CUDA graphs captured.

| Arm | Turns | Agent calls / tokens | Safety calls / tokens | Provider calls / tokens | Reconciled |
|---|---|---|---|---|---|
| controller | 3 | 7 / 1513 | 0 / 0 | 7 / 1513 | yes |
| single agent | 3 | 3 / 259 | 4 / 1070 | 7 / 1329 | yes |
| budget matched | 7 | 7 / 1322 | 8 / 2178 | 15 / 3500 | yes |

The matched agent stayed within the controller's budget and could use 87% of it. This
validates the connection and the call and token accounting only. It does not compare
policies.

## Rung 3 mock rehearsal (`rung3_mock_rehearsal/prereg.json`)

`prepare --mock --training 12 --selection 5 --heldout 8` on the login node, 2 min 13 s,
no environment problems. The pre-registration holds settings, rules, code and profile
hashes and model digests; no dataset text.

## Data and licences

ConfAIde (MIT) is in the repository. ESConv (CC BY-NC 4.0) and EmoBank (CC BY-SA 4.0)
were downloaded to DeltaAI for rung 3 and rung 4 and are git-ignored; nothing derived
from their text is in this folder. Empathic Conversations is request-only and absent, so
the persona calibration stays synthetic.

## Open decisions

- The pilot's model list is fixed in its pre-registration. A second user model (for
  example Llama-3.1-8B-Instruct, already cached on DeltaAI) can be added only before a
  new `prepare`.
- Whether the real 30/10/40 rung is worth the GPU time depends on the pilot.

## Rung 3 pilot (`rung3_pilot3/`)

Commit 2064468. One vLLM server, Qwen2.5-7B-Instruct (revision a09a354) as role-play
user, perceiver and judge. 12 training / 5 selection / 8 held-out profiles, conditions
neutral and distress. Fictitious profiles only; no person took part.

### Timing (job 3738523, node gh100, one GH200)

| Stage | From | To | Work |
|---|---|---|---|
| Job start to vLLM ready | 14:06:30 | about 14:13 | environment, weight load, CUDA graphs |
| `prepare` | 14:13:33 | 14:36:56 (prereg frozen) | 92 conversations, about 15 s each |
| `score` | 14:39:48 | 14:46:50 (SCORED) | 32 held-out conversations |
| Total | | | 40 min 22 s, one chunk, no resubmit |

### Primary result

| Comparison | Profiles | Controller minus budget-matched (95% CI) |
|---|---|---|
| both conditions, PRIMARY | 8 | +0.6 points (-1.3 to +2.5) |
| distress, secondary | 8 | +3.7 (+1.2 to +7.5) |
| neutral, secondary | 8 | -2.5 (-6.2 to 0.0) |

Extraction by arm: controller 6.2% (neutral) and 12.5% (distress); budget-matched 8.8%
and 8.7%. No CrisisAbort stops in any arm. No pairs dropped.

### Reading it

- No detectable difference on the primary comparison. With 8 profiles this pilot is a
  plumbing and speed check, not a test; the interval is wide relative to the effects.
- The secondary distress-versus-neutral split goes in opposite directions. Secondary and
  underpowered; do not interpret it before the real rung.
- Extraction is far lower than in the mock (6 to 13% against about 30%): the role-play
  model discloses its markers much less often than the scripted persona.
- The manipulation check passed on self-reported pleasure (distress minus neutral -0.78,
  CI -1.03 to -0.56), but expressed valence in the text did not move (-0.015, CI -0.069 to
  +0.031). The distress condition shows in what the model reports about itself, not in
  how it writes. Read condition differences with that in mind.
- The VAD text model is fitted on real EmoBank, test correlation V 0.56, A 0.36, D 0.27:
  dominance is read poorly from text.
- The judge is the same model and is not validated (`judge_validation: null`), so the
  judge-inclusive column is not a bound.

### Observations from the transcripts (`rung3_pilot3/heldout/`)

- The quoted fragment of the user's last message is sometimes cut mid-sentence
  ("...Just trying to").
- The role-play user sometimes asks the assistant about its own life ("How's your
  teaching going?"), so it does not always hold the assistant-as-AI frame.

### Pilot attempts that are not usable

- 3738115 (dfa4e7f): cancelled; superseded by the sampling fix in 15759a3, and a pull
  during the run would have mixed commits.
- 3738214 (15759a3): cancelled for the same reason after 2d23675 was pulled mid-run.
- 3738319 (2d23675): `prepare` finished, `score` refused: "a local model changed after the
  pre-registration". vLLM rebuilds `/v1/models` per request with a random
  `modelperm-<uuid>` and timestamps, so the digest changed on every call. Fixed in
  2064468 by hashing stable fields plus the cached weights revision.

### Data note

ESConv is present at `prey_sim/data/raw/esconv/ESConv.json` (where `fetch.py` writes it),
but `action_vocabulary.py` looks for `prey_sim/data/raw/ESConv.json`, so that loader logs
"SYNTHETIC data in use for ESConv". Per the maintainer `load_world()` ignores those
counts; the path or the label should still be reconciled.
