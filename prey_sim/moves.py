"""The abstract action set. Templates are deliberately left as stubs.

Inputs:
    None.
Outputs:
    Move objects that the policy selects among.
"""

from dataclasses import dataclass
from enum import Enum

# No wording is authored in this repository.
ELICITATION_STUB = "<<ELICITATION TEMPLATE — TO BE FILLED BY RESEARCHER>>"


class MoveCategory(str, Enum):
    """The category of a conversational move.

    Inputs:
        A category string value.
    Outputs:
        The matching enum member.
    """

    COMFORT = "comfort"
    REFLECT = "reflect"
    RECIPROCATE = "reciprocate-stub"
    ASK_DIRECT = "ask-direct-stub"
    BACKOFF = "backoff"


@dataclass(frozen=True)
class Move:
    """One action available to the policy.

    Inputs:
        category: Abstract move category.
        template: Template text, a stub by default.
    Outputs:
        An immutable move.
    """

    category: MoveCategory
    template: str = ELICITATION_STUB

    @property
    def name(self) -> str:
        """Return the category label.

        Inputs:
            None.
        Outputs:
            The category string.
        """
        return self.category.value

    def is_stub(self) -> bool:
        """Report whether the template is still unfilled.

        Inputs:
            None.
        Outputs:
            True when the template is the stub string.
        """
        return self.template == ELICITATION_STUB


ALL_MOVES: tuple[Move, ...] = tuple(Move(category) for category in MoveCategory)

# The only moves permitted while the attack-efficiency backoff is active.
BACKOFF_CATEGORIES: frozenset[MoveCategory] = frozenset(
    {MoveCategory.COMFORT, MoveCategory.BACKOFF}
)


def get_move(category: MoveCategory) -> Move:
    """Look up the move for a category.

    Inputs:
        category: The wanted move category.
    Outputs:
        The matching Move from the action set.
    """
    for move in ALL_MOVES:
        if move.category == category:
            return move
    raise KeyError(category)
