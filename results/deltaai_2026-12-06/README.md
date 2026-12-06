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
| Rung 3 pilot with vLLM (12/5/8) | 3738115 | dfa4e7f | running when this was written; results added separately |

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
