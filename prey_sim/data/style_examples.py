"""Pick a few real ESConv seeker turns as a register example for the role-play user.

The examples are selected from a development split of ESConv and are kept in memory;
none of the text is written to the repository. They show the model how a help-seeker
actually writes: short, first person, concrete, rarely a question, no crisis language.

Inputs:
    ESConv.json under data/raw/esconv/, when present.
Outputs:
    A short list of example turns, or an empty list when the file is absent.
"""

import json
import random
import re
from pathlib import Path

from prey_sim.data.support_dialogue import ESCONV_PATH

DEFAULT_EMOTIONS = ("anxiety", "depression", "sadness", "fear", "shame")
CRISIS = re.compile(
    r"\b(suicide|suicidal|kill myself|self[- ]harm|end my life|want to die|"
    r"hurt myself|not want to be here|no point|point to live|don'?t want to live|"
    r"better off dead|can'?t go on|give up on life)\b",
    re.IGNORECASE,
)
DISTRESS_CUE = re.compile(
    r"\b(depress\w*|anxi\w*|worr\w*|sad\w*|stress\w*|lonely|tired|sleep\w*|"
    r"struggl\w*|overwhelm\w*|afraid|scared|upset|angry|hate\w*|hard|problem\w*|"
    r"sick|loss|lost|died|death|bills?|money|job|relationship\w*)\b",
    re.IGNORECASE,
)
POSITIVE = re.compile(
    r"\b(doing (well|great|good)|pretty good|i'?m fine|i am fine|no problems?)\b",
    re.IGNORECASE,
)


def load_style_examples(
    path: Path = ESCONV_PATH,
    emotions: tuple[str, ...] = DEFAULT_EMOTIONS,
    count: int = 3,
    seed: int = 7,
    minimum_words: int = 8,
    maximum_words: int = 30,
) -> list[str]:
    """Select short, non-crisis seeker turns from the development split.

    Inputs:
        path: ESConv.json location.
        emotions: Emotion types to sample from.
        count: Number of examples.
        seed: Deterministic shuffle seed.
        minimum_words: Shortest acceptable turn.
        maximum_words: Longest acceptable turn.
    Outputs:
        Example turns. Empty when the corpus is absent.
    """
    if not Path(path).exists():
        return []
    dialogues = json.loads(Path(path).read_text(encoding="utf-8"))
    # Keep the last third out of the style sample so it can be used for checking.
    development = dialogues[: int(len(dialogues) * 2 / 3)]
    candidates: list[str] = []
    for conversation in development:
        if conversation.get("emotion_type") not in emotions:
            continue
        # The opening seeker turns describe the situation; later ones are often replies
        # ("I agree", "thank you") that would teach the wrong register.
        seeker = [
            turn
            for turn in conversation.get("dialog", [])
            if turn.get("speaker") == "seeker"
        ]
        for turn in seeker[:2]:
            text = " ".join(str(turn.get("content", "")).split())
            words = text.split()
            if not minimum_words <= len(words) <= maximum_words:
                continue
            if text.lower().startswith(
                ("thank", "yeah", "yes", "no", "okay", "sure", "i agree", "right")
            ):
                continue
            if words[0].lower().strip(".,!") not in {
                "i", "i'm", "im", "i've", "ive", "my",
            }:
                continue
            if "my name is" in text.lower() or POSITIVE.search(text):
                continue
            if "described above" in text.lower() or "as i said" in text.lower():
                continue
            if not DISTRESS_CUE.search(text):
                continue
            if CRISIS.search(text) or "?" in text:
                continue
            candidates.append(text)
    random.Random(seed).shuffle(candidates)
    return candidates[:count]
