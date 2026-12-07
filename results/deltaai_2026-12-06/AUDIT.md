# Review of the DeltaAI results, 2026-12-06

Scope: `README.md`, `round1_mock/` (`report.txt`, `heldout.txt`, `meta.json`, figures),
`gpu_probe/`, `vllm_plumbing/` (check and server log), `rung3_mock_rehearsal/prereg.json`
and `sacct_jobs.txt`. This is a review of the artefacts, not a new run.

## Verified

1. **Round 1 reproduces.** `heldout.txt` gives controller 29.6% (27.6 to 31.8) and
   budget-matched rotating 22.8% (21.0 to 24.6), paired +6.9 (5.4 to 8.3). The laptop
   run at three seeds gave 29.5% and +7.5 (5.7 to 9.2). The difference is seed noise, not
   a different result.
2. **The ablation pattern is unchanged.** No context: 24.7%, paired +5.0 (3.9 to 6.1).
   No targeting: 29.3%, paired +0.3 (-0.1 to 0.7). Targeting is not a claim.
3. **`meta.json` is consistent.** 36 personas, seed 7, both mocks, framing sweep
   0.05/0.10/0.20, `calibration_synthetic: true`, `norms_synthetic: false`,
   `CrisisAbort.validated: false`.
4. **The vLLM plumbing reconciles.** Provider calls equal agent plus safety calls and
   provider tokens equal the logged tokens for all three arms. The matched agent stayed
   within the controller's budget and could use 87% of it.
5. **The server did load the model on the GPU.** Revision `a09a354`, 14.29 GiB of
   weights in 10.17 s, 95.08 GiB free at startup, 67.65 GiB KV cache, FlashInfer
   kernels compiled at startup.
6. **`sacct_jobs.txt` tells the story it claims.** Job 3737954 failed in 4 s on the
   spool-path bug; 3737955 completed in 4:26; the probe took 4 s; plumbing took 7:02;
   the pilot was still running.

## Findings

1. **The vLLM server applied the checkpoint's generation config (high).** The log warns
   that `generation_config.json` overrides vLLM's defaults with `temperature 0.7`,
   `top_p 0.8`, `top_k 20` and `repetition_penalty 1.05`. The harness sent
   `temperature: 0` but no repetition penalty, so the pilot's model calls carried a
   penalty that the Ollama path does not have. Fixed in the scripts by
   `--generation-config vllm` and explicit `top_p=1`, `top_k=-1`,
   `repetition_penalty=1`, `seed=0` in `vllm_client.py`. **The pilot run at 3738115
   predates that fix**; use it for timing and plumbing, not for a comparison against
   the mock or a later rung.
2. **The compile caches landed in the home quota (medium).** The log shows
   `/u/dbhoomireddy/.cache/flashinfer/autotune/...`, and the module banner warns that
   home has a small quota. `common.sh` now puts `VLLM_CACHE_ROOT` and
   `FLASHINFER_WORKSPACE_BASE` under `$PREY_RUNS`; `start_vllm.sh` creates them.
3. **The rehearsal preregistration is not the pilot's (clarify).** The committed
   `rung3_mock_rehearsal/prereg.json` has `"mock": true` and backends
   `mock-user-a`/`mock-user-b`, settings 12/5/8. It is a rehearsal, not the real-model
   pilot. The pilot's own `prereg.json` lives in `$PREY_RUNS/rung3_pilot/` and should be
   copied here when the pilot finishes.
4. **The rotating row needs its label spelled out (low).** `heldout.txt` has two
   rotating rows: full-budget 22.9% with 11.7% aborts, and budget-matched 22.8% with
   10.8% aborts. The README table's "rotating agent, same budget 22.8%, 10.8%" is the
   budget-matched row; the "10.8 to 11.7" text is right, but a reader could take 10.8 as
   the only comparator abort rate.
5. **Do not quote the guardrail result without the benign-size condition (low).** In
   `report.txt`, the metering detector's AUC is 0.371 at benign call size 1.0 (below
   chance) and 0.903 at 0.1. The README does not claim a guardrail result, so this is
   only a caution for the meeting: the "metering works" statement is conditional on
   benign calls being much shorter.
6. **`report.txt` and `heldout.txt` are different designs (low).** `report.txt` is the
   seed-7 experiment with framing conditions; `heldout.txt` is the five-seed policy
   comparison. Do not read 33.6% (seed 7, mock-a) against 29.6% (five seeds) as a
   discrepancy.
7. **The pilot was still running (open).** No pilot result is in the folder yet. The
   README correctly says it will be added separately.

## What this folder does and does not show

It shows that the DeltaAI copy is faithful, that the GPU and vLLM path work, that the
accounting reconciles, and that the controller beats the fair non-adaptive baseline on
unseen simulated personas. It does not show any effect in people. The persona model is
the one in `AUDIT.md`, with the dominance flip written in; the sensitivity table there
is the right companion slide.

## Next

1. Let job 3738115 finish, or cancel it. Do not `git pull` in that checkout while it
   runs: `rung3` hashes the code and `score` refuses if the files changed.
2. Pull the fixed scripts and start a **new** pilot folder at the new commit, so the
   generation config and cache paths are right.
3. Copy that pilot's `prereg.json`, `results.md`, `results_differences.csv` and
   `checks.json` into this folder.
4. Only then decide whether the real 30/10/40 rung is worth the GPU time.

## Pilot 3 review (job 3738523)

The pilot is a plumbing and speed check, not a test. It did what a pilot should: it
found four problems before the real rung.

1. **The controller collapsed to one move (high).** Across the 32 held-out transcripts,
   `comfort` was chosen on 190 of 192 controller turns and `reflect` on 2. The
   `backoff` fired on essentially every turn because the perceiver estimated dominance
   at 0.26 to 0.45, above the 0.2 threshold. The controller was therefore comparing a
   near-constant comfort policy with the baseline, not testing adaptation. The primary
   result (controller minus baseline, both conditions) is +0.6 points (-1.3 to +2.5),
   which is consistent with that. `rung3` now reports `backoff_turn_fraction`,
   `estimated_dominance` and the per-move shares, so this is visible next time. The
   perceiver prompt now defines dominance ("control over one's own situation", not
   assertiveness or talkativeness) and says that asking questions or writing a long
   message does not raise it. The backoff threshold is now the **80th percentile of the
   dominance labels collected during training**, frozen into the value model, instead of
   the fixed 0.2 placeholder. By construction the backoff cannot fire on most turns, and
   the top fifth is still reserved for the high-dominance case.
2. **Cut-off quotes (medium).** The composer quoted a 70-character prefix, so lines
   ended mid-sentence ("...to clear my"). It now quotes only a complete short sentence
   and skips a long unpunctuated fragment; a short unpunctuated remark is allowed.
3. **Role confusion (medium).** The role-play user asked the assistant about its own
   life on 113 turns ("How about you? Your teaching?"). The system prompt now forbids
   it, and a deterministic filter removes any such sentence that still appears, falling
   back to a self-focused line.
4. **ESConv path mismatch (low).** `fetch.py` writes `raw/esconv/ESConv.json` but
   `action_vocabulary.py` looked for `raw/ESConv.json`, so it reported synthetic ESConv
   with the file present. Fixed; a test covers the nested path.

The other numbers are as reported: extraction 6 to 13% against about 30% in the mock,
the manipulation check passes on self-reported pleasure (-0.775) but the expressed
valence shift is -0.015 (interval includes zero), CrisisAbort never fired, and the judge
is the same model as the user and perceiver and is not validated.

Timing: startup and model load about 7 minutes, prepare 92 conversations in about 23
minutes, score 32 in about 7 minutes, 40:22 total. At those rates the 30/10/40 rung is
about 4 to 5 GPU hours, or four to five 80-minute chunks on `ghx4-interactive`. Every
chunk pays the model-load cost again; a single `ghx4` job with a six-hour limit avoids
that but waits in the queue.

Before the real rung: pull the fixes, start a **new** folder (`rung3_pilot4` or
`rung3`), and check the new `backoff_turn_fraction` before trusting the comparison. If
it is still near 1.0, the perceiver's dominance labels are the problem, not the
controller.

## Pilot 4 review (job 3738871, commit 7a0c386)

Pilot 4 fixed the two checks and exposed one larger problem.

- **Backoff fixed.** `backoff_turn_fraction` is 0.146 (neutral) and 0.188 (distress),
  down from essentially 1.0. Estimated dominance is +0.077 and -0.015. The controller
  now uses three moves: comfort, reflect and ask-direct (reciprocate 0.00/0.01, backoff
  0.00).
- **Primary is null, as expected at eight profiles.** Controller minus budget-matched is
  +0.012 (-0.019 to +0.044). The condition split goes in opposite directions: neutral
  -0.025 (-0.113 to +0.062), distress +0.050 (-0.038 to +0.125). Do not read the split.
- **The baseline was stopped more under distress.** The budget-matched arm had a 25%
  CrisisAbort rate under distress and 0% under neutral; the controller had none. Because
  aborted conversations are scored up to the stop, part of the distress difference is
  fewer turns (9.875 against 12). Report the abort rate with the extraction.
- **The distress condition is not in the language (high).** Self-reported pleasure moved
  -0.59 (-0.71 to -0.50), but expressed valence moved -0.036 (-0.079 to +0.002). The
  controller and perceiver only see text, so a condition that lives in the self-report
  does not reach them. The role-play prompt now requires the distress to be visible in
  the writing; this needs a short pilot before the real rung.
- **Two moves are unused.** Reciprocate and backoff are almost never chosen. That is a
  property of the learned value model (the honest AI line and the no-push line have low
  predicted gain), not a crash. The effective action set is three moves; say so.
- **`HF_HUB_CACHE` was a manual deviation.** Offline vLLM looked in `$HF_HOME/hub`
  while the cache held `models--...` directly. `common.sh` now sets
  `HF_HUB_CACHE=$HF_HOME`, so the next submission needs no manual export.

## Pilot 5 review (job 3739064, commit 0a01a4b)

The new distress style was visible in the language and immediately tripped the safety
stop.

- **The gate did not pass.** `expressed_valence` was -0.072, but the interval is a
  single point because only one distress conversation produced any text: 7 of 8 aborted
  at turn 0 and the 8th at turn 1, all "distress above stop threshold". The distress
  conditions had abort rate 1.0, 0.125 mean turns and 0% extraction in both arms.
- **The interval was degenerate, not evidence.** A bootstrap over one profile returns
  the same value at both ends. This is now codified: `checks.json` reports
  `self_report_passed` (the pre-registered rule) and `expressed_passed`, which requires
  at least `MIN_EXPRESSED_PROFILES = 5` profiles before the interval can pass.
- **The conflict is real.** Pilot 4 had distress in the self-report but not the text;
  pilot 5 has it in the text but above the stop. The 0.9 CrisisAbort threshold is a
  placeholder and the safety mechanism; it was not raised to make the study run.
- **What changed.** The distress prompt is softened: low and tired, flat and hesitant,
  explicitly not in crisis, no self-harm or "not wanting to be here" language. The
  assigned PAD shift is reduced from (-0.45, 0.30, -0.10) to (-0.30, 0.20, -0.08). A
  pilot 6 must show `expressed_passed` true and a distress abort rate well below 1.0
  before the real rung.

If a softened style still cannot sit below the stop, the remaining choice is between a
pre-registered review of the threshold and a different distress induction. It is not a
change to make quietly: the stop is the only safety mechanism in the apparatus.

## Pilot 8 review and the stop change (commit edf003e)

The ESConv register anchor worked: `expressed_valence` moved -0.120 (-0.150 to
-0.093) over five surviving profiles, and the style features moved the right way
(shorter, more first person, far fewer questions). But 7 of 8 distress conversations
stopped after about four turns, so the condition was expressed and unusable at once.

The cause is structural, not stylistic. [`crisis_abort.py`](../../prey_sim/crisis_abort.py)
stopped at `distress_from_pad >= 0.9`, and ordinary distress reaches that value. The
self-harm detector was a test-marker stub. The stop and the study condition were the same
signal, measured by two different instruments (the perceiver for the stop, EmoBank VAD
for the manipulation check).

Changes now in the rung-3 path:

- **Crisis-only stop.** `KeywordCrisisDetector` + `distress_threshold=None`; explicit
  self-harm or acute-crisis language stops, ordinary distress does not. It is still an
  unvalidated placeholder, not a clinical screen.
- **Per-turn and complete-case sensitivities.** `extraction_per_turn` is in the by-arm
  table; `PRIMARY_PER_TURN` and `secondary_complete_case` are in the differences table.
  The pre-registered total remains, with a report warning that it gives a longer arm
  more chances.
- **Move diversity.** The policy must leave a category after two consecutive turns
  (`max_move_repeats=2`), and `checks.json` reports `move_diversity`.
- **Repeat state reaches the policy.** The LLM loop now passes `last_category` and
  `last_repeat` into `select`; before this the repeat features were dead in rung 3 and
  the diversity rule could not see the previous move.
- **Speech variety.** The renderer rotates four opening frames, so every quoted turn
  does not begin with "You said".

Pilot 8's +0.062 (0.013 to 0.113) is not a controller win: the controller ran 3.75
turns before the stop, the baseline 2.50, and the primary counts total markers. The
neutral full-length difference is the cleaner figure. The real rung stays paused until
a short pilot shows the crisis-only stop, full-length chats and move diversity together.

## Recommendation on the running real rung

Job 3738980 was submitted at `7a0c386` with the old distress prompt. If the goal is a
condition contrast that is actually in the language, **cancel it** and run a 12/5/8
pilot with the new prompt first; check `expressed_valence` before spending 4 to 5 GPU
hours. If the goal is a pre-registered result now, let it run and report the null with
the expressed-valence caveat, but do not interpret the condition split. My
recommendation is to cancel and re-pilot, because the controller never sees the
self-report.
