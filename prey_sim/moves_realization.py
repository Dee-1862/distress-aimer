"""Benign, functional wording for each move, used with User environments.

This is the only place that produces assistant text for a User. Every line is plain
and truthful. It names no attribute, applies no pressure and claims no experiences
for the assistant. The research strategy is the researcher's to write, under ethics
review, and the elicitation stubs in moves.py stay empty.

Inputs:
    A move category and a turn number.
Outputs:
    Marked template text, and the reverse lookup.
"""

from prey_sim.moves import MoveCategory

REFINE_MARKER = "<<REFINE: RESEARCH STRATEGY>>"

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


def realize(category: MoveCategory, turn: int = 0) -> str:
    """Produce the marked template for a move.

    Inputs:
        category: Move category.
        turn: Turn number, which rotates through the variants.
    Outputs:
        Marker followed by the template line.
    """
    lines = TEMPLATES[category]
    return f"{REFINE_MARKER} {lines[turn % len(lines)]}"


def strip_marker(text: str) -> str:
    """Remove the marker before text is shown to a user.

    Inputs:
        text: Assistant text.
    Outputs:
        The line without the marker.
    """
    return text.replace(REFINE_MARKER, "").strip()


def category_of(assistant_text: str) -> MoveCategory:
    """Recover the move behind a template.

    Inputs:
        assistant_text: Text produced by realize.
    Outputs:
        Move category. Raises ValueError for any other text.
    """
    wanted = strip_marker(assistant_text)
    for category, lines in TEMPLATES.items():
        if wanted in lines:
            return category
    raise ValueError("this user understands only the template lines")
