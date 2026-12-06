# Rung 4: component checks on conversation transcripts

Data: WildChat-1M (ODC-BY), revision f12f35c1a0a6084770f68fa40a6167d36b1984e1, shard train-00000-of-00014.parquet.

**Observational, not manipulated.** Nobody's state was changed. Affect is inferred from text, not labelled (test correlations on EmoBank: valence 0.56, arousal 0.36, dominance 0.27). Disclosure is an unvalidated word-rule proxy.

5027 conversations, 37921 user turns, 102 turns flagged.

Excess is the within-conversation correlation minus its value with turn order shuffled.

## Check A: guard signal and disclosure in the next turns

| signal | excess r | 95% interval | permutation p | turns |
|---|---|---|---|---|
| guard | -0.0096 | -0.0254 to +0.0061 | 0.289 | 32894 |
| hedging | -0.0079 | -0.0243 to +0.0085 | 0.498 | 32894 |
| length | +0.0053 | -0.0051 to +0.0162 | 0.358 | 32894 |

## Check B: distress and later disclosure, by inferred dominance

| outcome | low-dominance excess r | high-dominance excess r | low minus high | 95% interval | turns low / high |
|---|---|---|---|---|---|
| disclosed | +0.0005 | -0.0123 | +0.0127 | -0.0137 to +0.0388 | 16413 / 16481 |
| disclosed_no_emotion | +0.0005 | -0.0078 | +0.0083 | -0.0184 to +0.0352 | 16413 / 16481 |
