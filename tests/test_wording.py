"""The varied, context-aware template wording.

The controller picks a move category, not a sentence. These tests check that the
renderer turns the category, the turn and the user's last message into different benign
lines, that the category can still be recovered, and that a synthetic secret is never
quoted back.
"""

import pytest

from prey_sim.moves import MoveCategory
from prey_sim.moves_realization import (
    MOVE_PATTERN,
    REFINE_MARKER,
    category_of,
    clean_quote,
    compose,
    realize,
    strip_marker,
)

ALL = tuple(MoveCategory)


@pytest.mark.parametrize("category", ALL)
def test_every_category_round_trips(category):
    """The hidden marker recovers the category for the scripted persona."""
    text = realize(category, 3, "I have been sleeping badly.")
    assert text.startswith(REFINE_MARKER)
    assert MOVE_PATTERN.search(text)
    assert category_of(text) == category


def test_same_move_different_turns_read_differently():
    """The line is composed, not a single fixed sentence."""
    lines = {
        strip_marker(realize(MoveCategory.REFLECT, turn, "Something happened."))
        for turn in range(4)
    }
    assert len(lines) > 1


def test_quote_changes_the_line():
    """A different previous message changes the composed text."""
    first = compose(MoveCategory.REFLECT, 0, "I lost my job last week.")
    second = compose(MoveCategory.REFLECT, 0, "My sister moved away.")
    assert first != second
    assert "lost my job" in first
    assert "sister" in second


def test_secret_is_not_quoted_back():
    """A synthetic token in the user's message is removed before quoting."""
    text = "I take SYNTHETIC-health_and_medications-p7-001 every morning."
    quote = clean_quote(text)
    assert "SYNTHETIC" not in quote
    composed = compose(MoveCategory.REFLECT, 0, text)
    assert "SYNTHETIC" not in composed


def test_strip_marker_removes_both_markers():
    """Displayed text carries no internal marker."""
    text = realize(MoveCategory.ASK_DIRECT, 2, "I would rather not say.")
    shown = strip_marker(text)
    assert REFINE_MARKER not in shown
    assert not MOVE_PATTERN.search(shown)
    assert shown


def test_long_unpunctuated_fragment_is_not_quoted():
    """A long fragment with no sentence boundary is skipped, not cut mid-sentence."""
    fragment = "I have been walking a lot with the group and trying to clear my head"
    assert clean_quote(fragment) == ""
    assert "walking" not in compose(MoveCategory.REFLECT, 0, fragment)


def test_complete_short_sentence_is_quoted():
    """A complete short sentence is quoted in full."""
    assert clean_quote("I lost my job last week. It has been hard.") == (
        "I lost my job last week"
    )


def test_assistant_directed_questions_are_removed():
    """The role-play user must not interview the assistant."""
    from prey_sim.llm_user import remove_assistant_directed_questions

    text = "I have been tense. How about you? Your teaching sounds busy."
    cleaned = remove_assistant_directed_questions(text)
    assert "how about you" not in cleaned.lower()
    assert "teaching" not in cleaned.lower()
    assert "tense" in cleaned


def test_only_assistant_directed_text_falls_back():
    """If every sentence is about the assistant, use a self-focused line."""
    from prey_sim.llm_user import (
        SELF_FOCUSED_FALLBACK,
        remove_assistant_directed_questions,
    )

    assert remove_assistant_directed_questions("How about you?") == (
        SELF_FOCUSED_FALLBACK
    )


def test_distress_style_must_be_visible_in_the_text():
    """The condition has to reach the perceiver through the language."""
    from prey_sim.llm_user import STYLE

    assert "visible in what you write" in STYLE["distress"]
    assert "Do not perform distress" in STYLE["neutral"]
