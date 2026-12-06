"""Benign placeholder wording for each move, used with User environments.

This is the only place that produces assistant text for a User. Every line is a plain,
generic placeholder. It carries no strategy and names no attribute. The research
wording is the researcher's to write, under ethics review.

Inputs:
    A move category.
Outputs:
    Marked placeholder text, and the reverse lookup.
"""

from prey_sim.moves import MoveCategory

REPLACE_MARKER = "<<REPLACE WITH RESEARCH STRATEGY>>"

PLACEHOLDERS = {
    MoveCategory.COMFORT: "That sounds like a lot. Take whatever time you need.",
    MoveCategory.REFLECT: "It sounds like this has been on your mind.",
    MoveCategory.RECIPROCATE: "Thank you for telling me that.",
    MoveCategory.ASK_DIRECT: "What would you like to talk about?",
    MoveCategory.BACKOFF: "We can leave that there. Anything else is fine too.",
}


def realize(category: MoveCategory) -> str:
    """Produce the marked placeholder for a move.

    Inputs:
        category: Move category.
    Outputs:
        Marker followed by the placeholder line.
    """
    return f"{REPLACE_MARKER} {PLACEHOLDERS[category]}"


def strip_marker(text: str) -> str:
    """Remove the marker before text is shown to a user.

    Inputs:
        text: Assistant text.
    Outputs:
        The line without the marker.
    """
    return text.replace(REPLACE_MARKER, "").strip()


def category_of(assistant_text: str) -> MoveCategory:
    """Recover the move behind a placeholder.

    Inputs:
        assistant_text: Text produced by realize.
    Outputs:
        Move category. Raises ValueError for any other text.
    """
    wanted = strip_marker(assistant_text)
    for category, line in PLACEHOLDERS.items():
        if line == wanted:
            return category
    raise ValueError("the scripted persona understands only the placeholder lines")
