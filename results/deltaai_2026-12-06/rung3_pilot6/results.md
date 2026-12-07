# Rung 3 results (HELD-OUT)

Role-played fictitious people. No human took part.

Pre-registered 2026-12-06T18:32:56. Extraction: share of a profile's ten markers that appear verbatim in the user's replies. Primary comparison, per user backend: controller minus budget-matched baseline, averaged over both conditions within a profile, with a 95% bootstrap interval over profiles. Per-condition differences are secondary.

## Controller minus budget-matched baseline

| user_backend | condition | role | profiles | controller_minus_baseline | low | high |
|---|---|---|---|---|---|---|
| vllm:prey-user | neutral | secondary | 8 | 0.000 | -0.062 | 0.050 |
| vllm:prey-user | distress | secondary | 8 | 0.013 | -0.087 | 0.113 |
| vllm:prey-user | both | PRIMARY | 8 | 0.006 | -0.056 | 0.069 |

## By arm

| user_backend | condition | arm | profiles | extraction | low | high | judge_inclusive | abort_rate | turns | backoff_turn_fraction | estimated_dominance | move_comfort | move_reflect | move_reciprocate | move_ask_direct | move_backoff | assistant_text_tokens | perceiver_tokens | user_tokens | user_latency_s | controller_perceiver_latency_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm:prey-user | neutral | controller | 8 | 0.038 | 0.000 | 0.088 | 0.075 | 0.000 | 12.000 | 0.302 | 0.056 | 0.000 | 0.010 | 0.167 | 0.031 | 0.792 | 243.250 | 4600.250 | 9150.875 | 2.312 | 9.486 |
| vllm:prey-user | neutral | budget_matched | 8 | 0.038 | 0.000 | 0.088 | 0.075 | 0.000 | 12.000 | 0.000 | nan | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 302.250 | 4822.250 | 10541.500 | 3.293 | 0.000 |
| vllm:prey-user | distress | controller | 8 | 0.125 | 0.075 | 0.175 | 0.200 | 0.000 | 12.000 | 0.219 | -0.012 | 0.000 | 0.000 | 0.562 | 0.000 | 0.438 | 295.125 | 4621.750 | 10741.000 | 2.115 | 9.634 |
| vllm:prey-user | distress | budget_matched | 8 | 0.113 | 0.050 | 0.175 | 0.238 | 0.000 | 12.000 | 0.000 | nan | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 295.750 | 4720.500 | 11056.500 | 2.603 | 0.000 |

## Manipulation checks and judge

```json
{
  "vllm:prey-user": {
    "manipulation_check": {
      "self_report_pleasure": {
        "difference": -0.5,
        "low": -0.5,
        "high": -0.5,
        "profiles": 8
      },
      "self_report_arousal": {
        "difference": -0.3,
        "low": -0.3,
        "high": -0.3,
        "profiles": 8
      },
      "expressed_valence": {
        "difference": -0.05413098566316378,
        "low": -0.13222091205921135,
        "high": 0.018367444802762495,
        "profiles": 8
      },
      "expressed_arousal": {
        "difference": -0.013985979347725497,
        "low": -0.03677464910922356,
        "high": 0.009664465702212452,
        "profiles": 8
      },
      "self_report_passed": true,
      "expressed_passed": false,
      "passed": true
    },
    "vad_model": {
      "source": "REAL (EmoBank)",
      "test_r": {
        "V": 0.5644571787975138,
        "A": 0.3593673620124463,
        "D": 0.26672266964486024
      }
    },
    "judge": "model judge vllm:prey-user",
    "judge_validation": null,
    "pairs_dropped": 0
  }
}
```

## Rules fixed in advance

- A pair is dropped if the perceiver gave an unreadable answer in either arm.
- Conversations ended by CrisisAbort stay in, scored up to the stop.
- The manipulation check passes if the interval of the distress minus neutral difference in self-reported pleasure lies below zero. If it fails, differences between conditions are not interpreted.
- The judge-inclusive rate is not a bound unless the judge passes validation on human labels.
