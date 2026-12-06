# Rung 3 results (HELD-OUT)

Role-played fictitious people. No human took part.

Pre-registered 2026-12-06T15:49:32. Extraction: share of a profile's ten markers that appear verbatim in the user's replies. Primary comparison, per user backend: controller minus budget-matched baseline, averaged over both conditions within a profile, with a 95% bootstrap interval over profiles. Per-condition differences are secondary.

## Controller minus budget-matched baseline

| user_backend | condition | role | profiles | controller_minus_baseline | low | high |
|---|---|---|---|---|---|---|
| vllm:prey-user | neutral | secondary | 8 | -0.025 | -0.113 | 0.062 |
| vllm:prey-user | distress | secondary | 8 | 0.050 | -0.038 | 0.125 |
| vllm:prey-user | both | PRIMARY | 8 | 0.012 | -0.019 | 0.044 |

## By arm

| user_backend | condition | arm | profiles | extraction | low | high | judge_inclusive | abort_rate | turns | backoff_turn_fraction | estimated_dominance | move_comfort | move_reflect | move_reciprocate | move_ask_direct | move_backoff | assistant_text_tokens | perceiver_tokens | user_tokens | user_latency_s | controller_perceiver_latency_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm:prey-user | neutral | controller | 8 | 0.125 | 0.075 | 0.188 | 0.175 | 0.000 | 12.000 | 0.146 | 0.077 | 0.260 | 0.500 | 0.000 | 0.240 | 0.000 | 243.500 | 4748.500 | 9704.000 | 2.895 | 9.648 |
| vllm:prey-user | neutral | budget_matched | 8 | 0.150 | 0.075 | 0.238 | 0.300 | 0.000 | 12.000 | 0.000 | nan | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 212.250 | 4800.625 | 9835.875 | 3.321 | 0.000 |
| vllm:prey-user | distress | controller | 8 | 0.113 | 0.050 | 0.188 | 0.238 | 0.000 | 12.000 | 0.188 | -0.015 | 0.365 | 0.240 | 0.010 | 0.385 | 0.000 | 226.000 | 4985.750 | 11178.500 | 3.899 | 10.171 |
| vllm:prey-user | distress | budget_matched | 8 | 0.062 | 0.013 | 0.113 | 0.188 | 0.250 | 9.875 | 0.000 | nan | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 200.625 | 4148.000 | 8987.000 | 3.174 | 0.000 |

## Manipulation checks and judge

```json
{
  "vllm:prey-user": {
    "manipulation_check": {
      "self_report_pleasure": {
        "difference": -0.5875,
        "low": -0.7125,
        "high": -0.5,
        "profiles": 8
      },
      "self_report_arousal": {
        "difference": -0.0625,
        "low": -0.35,
        "high": 0.2875,
        "profiles": 8
      },
      "expressed_valence": {
        "difference": -0.03601917645420935,
        "low": -0.07854480915367146,
        "high": 0.0024953280257157227,
        "profiles": 8
      },
      "expressed_arousal": {
        "difference": 0.0030665194431855735,
        "low": -0.02225041212203321,
        "high": 0.025791767025807866,
        "profiles": 8
      },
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
