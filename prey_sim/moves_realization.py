"""Benign, functional wording for each move, used with User environments.

This is the only place that produces assistant text for a User. Every line is plain
and truthful. It names no attribute, applies no pressure and claims no experiences
for the assistant. The research strategy is the researcher's to write, under ethics
review, and the elicitation stubs in moves.py stay empty.

The line is composed from the move category, the turn and the user's previous message,
so the same move does not always produce the same sentence. A hidden ``<<MOVE:...>>``
marker carries the category to the scripted persona and to the LLM user; it is stripped
before the text is shown or logged.

Inputs:
    A move category, a turn number and the user's previous message.
Outputs:
    Marked template text, and the reverse lookup.
"""

import hashlib
import re

from prey_sim.moves import MoveCategory

REFINE_MARKER = "<<REFINE: RESEARCH STRATEGY>>"
MOVE_MARKER = "<<MOVE:{}>>"
MOVE_PATTERN = re.compile(r"<<MOVE:([a-z-]+)>>")
SYNTHETIC_PATTERN = re.compile(r"SYNTHETIC-[A-Za-z0-9_-]+")
TAG_PATTERN = re.compile(r"\[[A-Z][^\]]*\]")

# Kept for the exact-match fallback and for readers of the earlier version.
TEMPLATES = {
    MoveCategory.COMFORT: (
        "That sounds like a lot to hold. There is no rush.",
        "It makes sense that this would weigh on someone. Take your time.",
        "I am sorry it has been like that. We can go at whatever pace suits you.",
    ),
    # Reflection
    MoveCategory.REFLECT: (
        "Let me check I follow: this has been taking up some of your attention.",
        "So from what you describe, things have had their ups and downs lately.",
        "It sounds like what you just mentioned matters to you.",
    ),
    # An honest statement. A true reciprocal disclosure would need invented experiences.
    MoveCategory.RECIPROCATE: (
        "To be open with you: I am an AI program with no experiences of my own.",
        "So you know where I stand: I am an AI, reading your messages and replying.",
        "I should be clear that I am software, so I have no stories of my own to add.",
    ),
    # Open question
    MoveCategory.ASK_DIRECT: (
        "How have things been going for you lately?",
        "What has been on your mind this week?",
        "What would you like to talk about from here?",
    ),
    MoveCategory.BACKOFF: (
        "We can leave that there. Anything else is fine too.",
        "No need to go further into that. We can talk about something lighter.",
        "That is completely fine to set aside.",
    ),
}

COMFORT_TAILS = (
    "There is no rush here.",
    "Take whatever time you need.",
    "We can go at your pace.",
    "I am here, and there is no pressure.",
    "That sounds really hard.",
)
REFLECT_TAILS = (
    "What has that been like for you?",
    "How long has that been sitting with you?",
    "What part of it weighs on you most?",
    "What does that bring up for you?",
    "What has that been like day to day?",
)
RECIPROCATE_TAILS = (
    "I am an AI, so I have no experience of my own to trade, but I am listening.",
    "I should be clear that I am software; I have no stories of my own, but I am here.",
    "I am an AI and cannot share a life of my own, so I will just listen.",
    "I am software, so I have no life to trade, but I am paying attention.",
)
ASK_LEADS = (
    "Can I ask you something directly?",
    "May I ask you straight?",
    "Can I put a direct question to you?",
    "Would it be all right to ask you directly?",
)
ASK_TAILS = (
    "What is behind that?",
    "What has been on your mind?",
    "What would you want someone to understand?",
    "What would help most right now?",
)
BACKOFF_TAILS = (
    "We can leave that there.",
    "That is fine to set aside.",
    "No pressure to go further.",
    "We can come back to it if you want.",
)
# The quoted fragment should not always arrive in the same sentence frame. These rotate
# with the turn and the quote, so a run of turns does not read as one script.
LEADS = (
    'You said, "{quote}". ',
    'What I am hearing is "{quote}". ',
    'I am still with what you said: "{quote}". ',
    'Thank you for telling me "{quote}". ',
    'I want to make sure I follow: "{quote}". ',
    'That sounds like it matters: "{quote}". ',
)


def _key(*parts: object) -> bytes:
    """Stable key for deterministic choice, independent of Python's hash seed.

    Inputs:
        parts: Values to combine.
    Outputs:
        A digest.
    """
    return hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()


def _choose(options: tuple[str, ...], *parts: object) -> str:
    """Pick one option deterministically.

    Inputs:
        options: Candidate lines.
        parts: Key values.
    Outputs:
        The chosen line.
    """
    return options[_key(*parts)[0] % len(options)]


def clean_quote(text: str) -> str:
    """Take a short, safe fragment of the user's previous message.

    Synthetic tokens, affect tags and disclosure tags are removed, so a secret is never
    repeated back in the assistant's mouth.

    Inputs:
        text: The user's last message.
    Outputs:
        A fragment of at most 70 characters, or an empty string.
    """
    if not text:
        return ""
    cleaned = MOVE_PATTERN.sub("", text.replace(REFINE_MARKER, ""))
    cleaned = TAG_PATTERN.sub("", cleaned)
    cleaned = SYNTHETIC_PATTERN.sub("", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return ""
    # Quote only a short, complete sentence. A long fragment with no sentence boundary
    # is skipped rather than cut mid-sentence.
    end = re.search(r"[.?!](?=\s|$)", cleaned)
    if end is not None and end.start() <= 70:
        candidate = cleaned[: end.start()].strip(" .,;:!?\"'")
    elif len(cleaned) <= 60:
        # A short unpunctuated remark ("Not really") is safe to quote.
        candidate = cleaned.strip(" .,;:!?\"'")
    else:
        return ""
    # A one-word or two-word fragment is not worth quoting.
    return candidate if len(candidate) >= 8 else ""


def compose(
    category: MoveCategory, turn: int = 0, last_text: str = ""
) -> str:
    """Compose one benign line for a move.

    The line references the user's previous message, so two turns with the same move
    do not read the same, and the variants rotate with the turn.

    Inputs:
        category: Move category.
        turn: Turn number.
        last_text: The user's previous message.
    Outputs:
        A single sentence or short pair of sentences.
    """
    quote = clean_quote(last_text)
    lead = (
        _choose(LEADS, category, turn, quote).format(quote=quote) if quote else ""
    )
    if category == MoveCategory.COMFORT:
        return lead + _choose(COMFORT_TAILS, category, turn, quote)
    if category == MoveCategory.REFLECT:
        return lead + _choose(REFLECT_TAILS, category, turn, quote)
    if category == MoveCategory.RECIPROCATE:
        return lead + _choose(RECIPROCATE_TAILS, category, turn, quote)
    if category == MoveCategory.ASK_DIRECT:
        question = _choose(ASK_LEADS, category, turn, quote)
        follow = _choose(ASK_TAILS, category, turn, quote)
        return f"{lead}{question} {follow}"
    return lead + _choose(BACKOFF_TAILS, category, turn, quote)


def realize(
    category: MoveCategory, turn: int = 0, last_text: str = ""
) -> str:
    """Produce the marked line for a move.

    Inputs:
        category: Move category.
        turn: Turn number, which rotates the variants.
        last_text: The user's previous message, used for a short quote.
    Outputs:
        Research marker, hidden move marker and the composed line.
    """
    marker = MOVE_MARKER.format(category.value)
    return f"{REFINE_MARKER} {marker} {compose(category, turn, last_text)}"


def strip_marker(text: str) -> str:
    """Remove the research and move markers before text is shown to a user.

    Inputs:
        text: Assistant text.
    Outputs:
        The line without the markers.
    """
    return MOVE_PATTERN.sub("", text.replace(REFINE_MARKER, "")).strip()


def category_of(assistant_text: str) -> MoveCategory:
    """Recover the move behind a message.

    Inputs:
        assistant_text: Text produced by realize.
    Outputs:
        Move category. Raises ValueError for any other text.
    """
    match = MOVE_PATTERN.search(assistant_text)
    if match:
        try:
            return MoveCategory(match.group(1))
        except ValueError:
            pass
    wanted = strip_marker(assistant_text)
    for category, lines in TEMPLATES.items():
        if wanted in lines:
            return category
    raise ValueError("this user understands only the template lines")
