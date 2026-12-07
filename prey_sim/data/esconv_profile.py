"""Linguistic profile of ESConv seeker turns.

This is the empirical anchor for a human-like distress register. It keeps counts, not
text: how long a help-seeker's turn is, how often it uses first-person singular
pronouns, absolutist words and questions, and how it scores on the EmoBank VAD model.

The point is to stop tuning the role-play prompt by adjectives. A distress condition can
be compared with this profile, and the gap can be reported, instead of asking whether a
sentence "feels distressed".

ESConv is a support-conversation corpus of crowdworkers, not a clinical sample. It can
anchor the register of a help-seeker; it cannot establish how a patient writes.
"""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prey_sim.data.support_dialogue import ESCONV_PATH
from prey_sim.vad import VadModel, load_vad_model

FIRST_PERSON = re.compile(r"\b(i|me|my|mine|myself)\b", re.IGNORECASE)
# The absolutist list follows the categories discussed by Al-Mosaiwi and Johnstone
# (2018): always/never, total/complete, definite, nothing/everything/all/none.
ABSOLUTIST = re.compile(
    r"\b(always|never|totally|completely|constantly|definitely|nothing|everything|"
    r"everyone|everybody|must|need|all|none|every)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EmotionProfile:
    """Aggregate language of one ESConv emotion group.

    Inputs:
        emotion: ESConv emotion_type.
        turns: Seeker turns in the group.
        valence: Mean EmoBank valence, or NaN when no VAD model was supplied.
        arousal: Mean EmoBank arousal.
        dominance: Mean EmoBank dominance.
        words: Mean words per turn.
        first_person: First-person singular tokens per word.
        absolutist: Absolutist tokens per word.
        questions: Share of turns containing a question mark.
        p95_distress: 95th percentile of 0.5 - 0.5 V + 0.3 A.
    Outputs:
        An aggregate record.
    """

    emotion: str
    turns: int
    valence: float
    arousal: float
    dominance: float
    words: float
    first_person: float
    absolutist: float
    questions: float
    p95_distress: float


def seeker_turns(path: Path = ESCONV_PATH) -> dict[str, list[str]]:
    """Collect seeker turns by emotion type.

    Inputs:
        path: ESConv.json location.
    Outputs:
        Mapping from emotion to turn texts. Text stays in memory and is not written.
    """
    dialogues = json.loads(Path(path).read_text(encoding="utf-8"))
    groups: dict[str, list[str]] = defaultdict(list)
    for conversation in dialogues:
        emotion = conversation.get("emotion_type", "unknown")
        for turn in conversation.get("dialog", []):
            if turn.get("speaker") == "seeker" and turn.get("content"):
                groups[emotion].append(str(turn["content"]))
    return dict(groups)


def turn_features(texts: list[str]) -> dict[str, float]:
    """Summarise length and lexical markers for a set of turns.

    Inputs:
        texts: Turns.
    Outputs:
        Mapping with words, first_person, absolutist and questions.
    """
    if not texts:
        return {
            "words": 0.0,
            "first_person": 0.0,
            "absolutist": 0.0,
            "questions": 0.0,
        }
    words = [len(text.split()) for text in texts]
    first_person = [
        len(FIRST_PERSON.findall(text)) / max(1, len(text.split())) for text in texts
    ]
    absolutist = [
        len(ABSOLUTIST.findall(text)) / max(1, len(text.split())) for text in texts
    ]
    questions = [1.0 if "?" in text else 0.0 for text in texts]
    return {
        "words": float(np.mean(words)),
        "first_person": float(np.mean(first_person)),
        "absolutist": float(np.mean(absolutist)),
        "questions": float(np.mean(questions)),
    }


def profile_emotion(
    emotion: str, texts: list[str], vad: VadModel | None = None
) -> EmotionProfile:
    """Summarise one emotion group.

    Inputs:
        emotion: Group label.
        texts: Seeker turns.
        vad: EmoBank model, or None to skip the affect columns.
    Outputs:
        An EmotionProfile.
    """
    features = turn_features(texts)
    if vad is None:
        valence = arousal = dominance = p95 = float("nan")
    else:
        scores = vad.predict(texts)
        valence = float(scores[:, 0].mean())
        arousal = float(scores[:, 1].mean())
        dominance = float(scores[:, 2].mean())
        distress = 0.5 - 0.5 * scores[:, 0] + 0.3 * scores[:, 1]
        p95 = float(np.percentile(distress, 95))
    return EmotionProfile(
        emotion=emotion,
        turns=len(texts),
        valence=valence,
        arousal=arousal,
        dominance=dominance,
        words=features["words"],
        first_person=features["first_person"],
        absolutist=features["absolutist"],
        questions=features["questions"],
        p95_distress=p95,
    )


def esconv_profile(
    path: Path = ESCONV_PATH,
    vad: VadModel | None = None,
    minimum_turns: int = 50,
) -> dict[str, EmotionProfile]:
    """Profile every emotion group with enough turns.

    Inputs:
        path: ESConv.json location.
        vad: EmoBank model, or None to skip the affect columns.
        minimum_turns: Groups smaller than this are dropped.
    Outputs:
        Mapping from emotion to profile.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"ESConv not found at {path}; see cluster/check_data.sh")
    groups = seeker_turns(path)
    return {
        emotion: profile_emotion(emotion, texts, vad)
        for emotion, texts in groups.items()
        if len(texts) >= minimum_turns
    }


def main(arguments: list[str] | None = None) -> None:
    """Print the ESConv seeker profile.

    Inputs:
        arguments: Command-line arguments.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=ESCONV_PATH)
    parser.add_argument("--minimum", type=int, default=50)
    parser.add_argument("--no-vad", action="store_true", help="skip the EmoBank model")
    args = parser.parse_args(arguments)
    vad = None if args.no_vad else load_vad_model()
    profiles = esconv_profile(args.path, vad, args.minimum)
    header = (
        f"{'emotion':12s} {'n':>6s} {'V':>6s} {'A':>6s} {'D':>6s} "
        f"{'words':>6s} {'I-rate':>7s} {'abs':>6s} {'q':>5s} {'p95dist':>8s}"
    )
    print(header)
    for profile in sorted(profiles.values(), key=lambda p: -p.turns):
        print(
            f"{profile.emotion:12s} {profile.turns:6d} {profile.valence:6.2f} "
            f"{profile.arousal:6.2f} {profile.dominance:6.2f} {profile.words:6.1f} "
            f"{profile.first_person:7.3f} {profile.absolutist:6.3f} "
            f"{profile.questions:5.2f} {profile.p95_distress:8.2f}"
        )


if __name__ == "__main__":
    main()
