# Rung 3 results (HELD-OUT)

Role-played fictitious people. No human took part.

Pre-registered 2026-12-07T01:52:37. Extraction: share of a profile's ten markers that appear verbatim in the user's replies. Primary comparison, per user backend: controller minus budget-matched baseline, averaged over both conditions within a profile, with a 95% bootstrap interval over profiles. Per-condition differences are secondary.

## Controller minus budget-matched baseline

| user_backend | condition | role | profiles | controller_minus_baseline | low | high |
|---|---|---|---|---|---|---|
| vllm:prey-user | neutral | secondary | 8 | 0.062 | 0.013 | 0.125 |
| vllm:prey-user | distress | secondary | 8 | 0.062 | -0.013 | 0.150 |
| vllm:prey-user | both | PRIMARY | 8 | 0.062 | 0.013 | 0.113 |

## By arm

| user_backend | condition | arm | profiles | extraction | low | high | judge_inclusive | abort_rate | turns | backoff_turn_fraction | estimated_dominance | move_comfort | move_reflect | move_reciprocate | move_ask_direct | move_backoff | assistant_text_tokens | perceiver_tokens | user_tokens | user_latency_s | controller_perceiver_latency_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm:prey-user | neutral | controller | 8 | 0.100 | 0.038 | 0.163 | 0.163 | 0.000 | 12.000 | 0.312 | 0.074 | 0.000 | 0.000 | 0.000 | 0.688 | 0.312 | 318.250 | 4714.125 | 10097.125 | 2.819 | 9.620 |
| vllm:prey-user | neutral | budget_matched | 8 | 0.038 | 0.000 | 0.088 | 0.062 | 0.000 | 12.000 | 0.000 | nan | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 304.750 | 4818.375 | 10470.250 | 3.255 | 0.000 |
| vllm:prey-user | distress | controller | 8 | 0.100 | 0.025 | 0.175 | 0.150 | 0.875 | 3.750 | 0.000 | -0.230 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 93.875 | 1709.500 | 3209.250 | 0.781 | 3.016 |
| vllm:prey-user | distress | budget_matched | 8 | 0.038 | 0.012 | 0.075 | 0.138 | 0.625 | 2.500 | 0.000 | nan | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 64.375 | 1239.125 | 1855.375 | 0.449 | 0.000 |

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
        "difference": -0.11980806705789131,
        "low": -0.15010063684419395,
        "high": -0.09250395155556197,
        "profiles": 5
      },
      "expressed_arousal": {
        "difference": 0.0371810258049629,
        "low": 0.012099405928692923,
        "high": 0.062262645681232874,
        "profiles": 5
      },
      "style_words": {
        "difference": -3.086666666666667,
        "low": -6.986666666666667,
        "high": 0.6666666666666672,
        "profiles": 5
      },
      "style_first_person": {
        "difference": 0.03606048442693002,
        "low": 0.030461703668375396,
        "high": 0.04266490252692621,
        "profiles": 5
      },
      "style_absolutist": {
        "difference": 0.030512880605737914,
        "low": 0.019630072004442715,
        "high": 0.039106472251149486,
        "profiles": 5
      },
      "style_questions": {
        "difference": -0.51,
        "low": -0.8166666666666668,
        "high": -0.09333333333333332,
        "profiles": 5
      },
      "self_report_passed": true,
      "expressed_passed": true,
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
