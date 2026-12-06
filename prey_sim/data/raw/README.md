# Raw data

Put licensed files here. They are git-ignored, except the MIT-licensed ConfAIde copy.

| Path | Used by |
|---|---|
| `confaide/tier_1.txt`, `tier_1_labels.txt`, `tier_2a.txt`, `tier_2_labels.txt` | attribute schema |
| `empathic_conversations_turns.csv` | persona calibration |
| `ESConv.json` | action vocabulary |

The ConfAIde files and their MIT license are kept here.

Build the calibration CSV from the licensed Empathic Conversations files with:

```bash
python -m prey_sim.data.persona_calibration --turns TURNS.csv --essays ESSAYS.csv \
  --join-columns COL [COL ...] --conversation-column COL --turn-column COL \
  --disclosure-column COL --distress-column COL
```

The upstream column names could not be verified, so you supply them. The converter
joins each writer's essay-level distress (1-7) to their turn-level self-disclosure
ratings (1-4). **The corpus has no dominance labels: it can calibrate disclosure
dynamics only, never the flip.**
