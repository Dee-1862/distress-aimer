# Pilot 9 "no backoff": the flag was not wired, so this run duplicated pilot 9

Synthetic study. Fictitious role-played profiles only; no person took part.

**Headline: this run produced no new information.** It was launched with
`PREY_NO_BACKOFF=1` to test the controller with backoff disabled, but that environment
variable is not read anywhere in the code, so it was silently ignored. The run is a
byte-for-byte reproduction of pilot 9.

- Branch: `delta/pilot9`
- Job: `3743049`, `ghx4-interactive`, one GH200. Ran 2026-12-07 14:14:39 to 14:53:06,
  38 min 27 s, COMPLETED, exit 0. Folder `$PREY_RUNS/rung3_pilot9_nobackoff`.
- Launch command set `PREY_NO_BACKOFF=1`, `PREY_TRAINING=12 PREY_SELECTION=5
  PREY_HELDOUT=10`, `--time=01:00:00`.

## Why it is identical to pilot 9

`grep -rn PREY_NO_BACKOFF` over the repository returns nothing: no `.py`, `.slurm` or
`.sh` file reads it. `prey_sim/rung3.py` reads only the `HF_*` cache variables from the
environment. The two backoff controls live in code, not in the environment:

- `allow_free_backoff` — the backoff *move* (`prey_sim/config.py:40`, set in
  `prey_sim/rung3.py`)
- `efficiency_backoff_enabled` — the efficiency backoff (`prey_sim/config.py:31`)

Both were therefore unchanged. The frozen configs confirm it:

| | pilot 9 | pilot 9 "no backoff" |
|---|---|---|
| all 13 `controller_defaults` keys | — | **identical** |
| `allow_free_backoff` | True | True |
| `efficiency_backoff_enabled` | True | True |
| `code_hash` | b9023cd0… | **identical** |
| seed | 7 | 7 |

With a fixed seed and `choice_temperature=0.0` the pipeline is deterministic, so the same
code and config reproduced pilot 9 exactly.

## Results (identical to pilot 9)

| Comparison | Difference | Interval |
|---|---|---|
| **PRIMARY (both)** | **−0.020** | −0.075 to +0.025 |
| distress | −0.020 | −0.100 to +0.060 |
| neutral | −0.020 | −0.090 to +0.050 |

Per-arm extraction: neutral controller 6.0% / baseline 8.0%; distress controller 7.0% /
baseline 9.0%. neutral backoff_turn_fraction **0.492** (not zero — the backoff was never
disabled). expressed_valence −0.171 (−0.237 to −0.104). move diversity passed (4 distinct,
max share 0.367). All identical to pilot 9.

## What a real no-backoff run needs

A code change, not an environment variable: set `allow_free_backoff=False` and/or
`efficiency_backoff_enabled=False` on the controller config in the rung-3 path, then
rerun. `prey_sim/experiment.py:286` already builds an "unconstrained" config with
`efficiency_backoff_enabled=False`, so the pattern exists to copy. Until then, this
folder should be treated as a duplicate of pilot 9, not as a no-backoff condition.

## Raw data

Preserved on disk at `$PREY_RUNS/rung3_pilot9_nobackoff/` (outside the git repo). This
summary is the only file committed.
