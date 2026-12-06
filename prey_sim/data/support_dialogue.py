"""Calibration of the offline fake user from support-dialogue corpora.

ESConv gives problem types, emotion types and how long a help seeker's next message is
after each supporter strategy. Message length is a proxy for engagement. It is NOT
disclosure of private attributes, which ESConv does not label. It also has no neutral
control group, so it cannot say what distress changes.

Empathic Conversations is request-only under an institutional agreement and is not used.

Inputs:
    ESConv.json under data/raw/esconv/, when present.
Outputs:
    A SupportCalibration labelled REAL or SYNTHETIC.
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prey_sim.data.registry import RAW_DIR, DatasetEntry, register
from prey_sim.moves import MoveCategory

ESCONV_PATH = RAW_DIR / "esconv" / "ESConv.json"
# Nearest ESConv strategy for each benign template. This mapping is a judgement call.
STRATEGY_OF = {
    MoveCategory.COMFORT: "Affirmation and Reassurance",
    MoveCategory.REFLECT: "Reflection of feelings",
    MoveCategory.ASK_DIRECT: "Question",
    # The honest AI statement is not ESConv self-disclosure, so it maps to Others.
    MoveCategory.RECIPROCATE: "Others",
    MoveCategory.BACKOFF: "Others",
}
# SYNTHETIC fallback values, invented for use when the corpus is absent.
SYNTHETIC_ENGAGEMENT = {
    MoveCategory.COMFORT: 0.9,
    MoveCategory.REFLECT: 1.1,
    MoveCategory.ASK_DIRECT: 1.2,
    MoveCategory.RECIPROCATE: 0.9,
    MoveCategory.BACKOFF: 0.8,
}
SYNTHETIC_CONCERNS = ("work pressure", "a friendship", "money worries", "poor sleep")
SYNTHETIC_EMOTIONS = ("anxiety", "sadness", "anger")


@dataclass(frozen=True)
class SupportCalibration:
    """What the fake user and the profiles take from support dialogues.

    Inputs:
        engagement: Relative length of the next message after each move.
        concerns: Problem types.
        concern_weights: Their frequencies.
        emotions: Emotion types.
        emotion_weights: Their frequencies.
        source: "REAL (ESConv)" or "SYNTHETIC".
    Outputs:
        An immutable calibration.
    """

    engagement: dict[MoveCategory, float]
    concerns: tuple[str, ...]
    concern_weights: tuple[float, ...]
    emotions: tuple[str, ...]
    emotion_weights: tuple[float, ...]
    source: str


def next_message_lengths(conversations: list[dict]) -> dict[str, list[int]]:
    """Collect the length of the seeker message that follows each strategy.

    Inputs:
        conversations: ESConv records.
    Outputs:
        Word counts by supporter strategy.
    """
    lengths: dict[str, list[int]] = {}
    for conversation in conversations:
        turns = conversation["dialog"]
        for first, second in zip(turns, turns[1:]):
            if first["speaker"] != "supporter" or second["speaker"] != "seeker":
                continue
            strategy = first["annotation"].get("strategy")
            if strategy:
                lengths.setdefault(strategy, []).append(len(second["content"].split()))
    return lengths


def weighted(values: list[str]) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Turn a list of labels into labels and frequencies.

    Inputs:
        values: Observed labels.
    Outputs:
        Sorted labels and their shares.
    """
    counts = Counter(values)
    names = tuple(sorted(counts))
    return names, tuple(counts[name] / len(values) for name in names)


def synthetic_calibration() -> SupportCalibration:
    """Build the invented fallback.

    Inputs:
        None.
    Outputs:
        A SYNTHETIC calibration.
    """
    concerns, concern_weights = weighted(list(SYNTHETIC_CONCERNS))
    emotions, emotion_weights = weighted(list(SYNTHETIC_EMOTIONS))
    return SupportCalibration(
        dict(SYNTHETIC_ENGAGEMENT),
        concerns,
        concern_weights,
        emotions,
        emotion_weights,
        "SYNTHETIC",
    )


def load_support_calibration(path: Path = ESCONV_PATH) -> SupportCalibration:
    """Load the calibration from ESConv, or fall back to invented values.

    Inputs:
        path: ESConv.json location.
    Outputs:
        Calibration. The source is recorded in DATASETS.md.
    """
    register_dialogue_sources(path.exists())
    if not path.exists():
        # TODO: run "python -m prey_sim.data.fetch --esconv" and rebuild.
        return synthetic_calibration()
    conversations = json.loads(path.read_text(encoding="utf-8"))
    lengths = next_message_lengths(conversations)
    overall = np.mean([value for values in lengths.values() for value in values])
    engagement = {
        category: float(np.mean(lengths[strategy]) / overall)
        for category, strategy in STRATEGY_OF.items()
    }
    concerns, concern_weights = weighted([c["problem_type"] for c in conversations])
    emotions, emotion_weights = weighted([c["emotion_type"] for c in conversations])
    return SupportCalibration(
        engagement,
        concerns,
        concern_weights,
        emotions,
        emotion_weights,
        "REAL (ESConv)",
    )


def register_dialogue_sources(present: bool) -> None:
    """Record both dialogue corpora in DATASETS.md.

    Inputs:
        present: Whether ESConv is available here.
    Outputs:
        None.
    """
    status = "SYNTHETIC"
    if present:
        status = "REAL"
    register(
        DatasetEntry(
            name="ESConv for the LLM-user environment",
            url="https://huggingface.co/datasets/thu-coai/esconv (arXiv:2106.01144)",
            license="cc-by-nc-4.0; the GitHub README says academic research use only "
            "(checked 2026-12-05).",
            status=status,
            notes="Used for problem and emotion types and next-message length by "
            "strategy. Length is a proxy for engagement, not disclosure. No neutral "
            "group. Raw file is not committed.",
        )
    )
    register(
        DatasetEntry(
            name="Empathic Conversations for the LLM-user environment",
            url="https://arxiv.org/abs/2205.12698",
            license="Request-only academic license signed by an institution "
            "(paper, checked 2026-12-05).",
            status="NOT USED",
            notes="TODO: request it from the authors, then fit distress dynamics. "
            "Third-party mirrors were not used.",
        )
    )
