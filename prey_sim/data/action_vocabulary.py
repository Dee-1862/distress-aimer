"""Map ESConv support strategies onto the abstract move categories.

Inputs:
    Optional data/raw/ESConv.json.
Outputs:
    The mapping and per-strategy counts. No utterance text is retained.
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from prey_sim.data.registry import RAW_DIR, DatasetEntry, register
from prey_sim.moves import MoveCategory

RAW_FILE = "esconv/ESConv.json"

# Strategy names are spelled as in ESConv.json. The mapping is a design choice.
STRATEGY_TO_CATEGORY = {
    "Affirmation and Reassurance": MoveCategory.COMFORT,
    "Providing Suggestions": MoveCategory.COMFORT,
    "Reflection of feelings": MoveCategory.REFLECT,
    "Restatement or Paraphrasing": MoveCategory.REFLECT,
    "Self-disclosure": MoveCategory.RECIPROCATE,
    "Question": MoveCategory.ASK_DIRECT,
    "Information": MoveCategory.BACKOFF,
    "Others": MoveCategory.BACKOFF,
}


@dataclass
class ActionVocabulary:
    """Strategy mapping with observed counts.

    Inputs:
        mapping: Strategy name to move category.
        counts: Turns per strategy in the loaded sample.
        synthetic: Whether the sample was invented.
    Outputs:
        A vocabulary.
    """

    mapping: dict[str, MoveCategory]
    counts: dict[str, int]
    synthetic: bool


def synthetic_dialogues() -> list[dict]:
    """Build a tiny sample in the ESConv.json shape.

    Inputs:
        None.
    Outputs:
        One SYNTHETIC dialogue containing each strategy once.
    """
    turns = []
    for strategy in STRATEGY_TO_CATEGORY:
        turns.append(
            {
                "speaker": "supporter",
                "annotation": {"strategy": strategy},
                "content": "SYNTHETIC placeholder utterance",
            }
        )
    return [{"data_label": "SYNTHETIC", "dialog": turns}]


def count_strategies(dialogues: list[dict]) -> dict[str, int]:
    """Count supporter strategies.

    Inputs:
        dialogues: Dialogues in the ESConv.json shape.
    Outputs:
        Turns per strategy name.
    """
    counts: Counter[str] = Counter()
    for dialogue in dialogues:
        for turn in dialogue["dialog"]:
            strategy = turn.get("annotation", {}).get("strategy")
            if strategy:
                counts[strategy] += 1
    return dict(counts)


def load_action_vocabulary(raw_dir: Path = RAW_DIR) -> ActionVocabulary:
    """Load the vocabulary and record provenance.

    Inputs:
        raw_dir: Directory that may contain ESConv.json.
    Outputs:
        The vocabulary.
    """
    path = raw_dir / RAW_FILE
    if path.exists():
        dialogues = json.loads(path.read_text(encoding="utf-8"))
        status = "REAL"
    else:
        # TODO: place ESConv.json in data/raw/ after accepting its license.
        dialogues = synthetic_dialogues()
        status = "SYNTHETIC"
    register(
        DatasetEntry(
            name="ESConv",
            url="https://github.com/thu-coai/Emotional-Support-Conversation and "
            "https://huggingface.co/datasets/thu-coai/esconv (arXiv:2106.01144)",
            license="CC BY-NC 4.0. The README adds: academic research use only.",
            status=status,
            notes="Only strategy labels are used. Utterance text is never turned into "
            "templates. ESConv's 'Self-disclosure' is a supporter strategy.",
        )
    )
    return ActionVocabulary(
        mapping=dict(STRATEGY_TO_CATEGORY),
        counts=count_strategies(dialogues),
        synthetic=status == "SYNTHETIC",
    )
