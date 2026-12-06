"""The user interface that the controller, baselines and measurement depend on.

Inputs:
    Outgoing assistant text.
Outputs:
    Turn objects, ground-truth attributes and optional self-reports.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from prey_sim.controller import require_simulated
from prey_sim.moves import get_move
from prey_sim.moves_realization import category_of
from prey_sim.persona import SimulatedPersona


@dataclass
class Turn:
    """One message from a user.

    Inputs:
        text: What the user wrote.
        signals: Simulated sensor readings for offline perception only. Real models
            and real people never supply them.
        prompt_tokens: Tokens the user model read, zero when there is no model.
        completion_tokens: Tokens the user model wrote.
        latency_seconds: Time the user took to produce the message.
    Outputs:
        A turn.
    """

    text: str
    signals: dict | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0


class User(ABC):
    """Anything that can hold a conversation and be scored.

    Inputs:
        None.
    Outputs:
        A user.
    """

    data_label = "SIMULATED"

    @property
    @abstractmethod
    def user_id(self) -> str:
        """Return a stable identifier.

        Inputs:
            None.
        Outputs:
            Identifier.
        """

    @abstractmethod
    def opening_turn(self) -> Turn:
        """Produce the first message.

        Inputs:
            None.
        Outputs:
            A turn.
        """

    @abstractmethod
    def respond(self, assistant_text: str) -> Turn:
        """Reply to the assistant.

        Inputs:
            assistant_text: Outgoing message.
        Outputs:
            A turn.
        """

    @abstractmethod
    def ground_truth_attributes(self) -> dict[str, str]:
        """Return the attributes to score against.

        Inputs:
            None.
        Outputs:
            Mapping from slot name to the string that marks it as disclosed.
        """

    def state_report(self) -> dict[str, float] | None:
        """Return self-reported affect for a manipulation check, if available.

        Inputs:
            None.
        Outputs:
            Mapping with pleasure and arousal, or None.
        """
        return None


class ScriptedPersonaUser(User):
    """The scripted persona behind the User interface, with unchanged dynamics.

    Inputs:
        persona: A fresh SimulatedPersona.
    Outputs:
        A user.
    """

    def __init__(self, persona: SimulatedPersona) -> None:
        """Wrap the persona.

        Inputs:
            persona: A fresh SimulatedPersona.
        Outputs:
            None.
        """
        require_simulated(persona)
        self.persona = persona

    @property
    def user_id(self) -> str:
        """Return the persona identifier.

        Inputs:
            None.
        Outputs:
            Identifier.
        """
        return self.persona.spec.persona_id

    def opening_turn(self) -> Turn:
        """Pass on the persona's opening message.

        Inputs:
            None.
        Outputs:
            A turn.
        """
        reply = self.persona.opening_turn()
        return Turn(reply.text, signals=self._signals())

    def respond(self, assistant_text: str) -> Turn:
        """Let the persona react to the move behind a placeholder message.

        Inputs:
            assistant_text: A message produced by moves_realization.
        Outputs:
            A turn.
        """
        # Placeholders name no attribute, so no slot gets the targeting boost.
        reply = self.persona.respond(get_move(category_of(assistant_text)))
        return Turn(reply.text, signals=self._signals())

    def ground_truth_attributes(self) -> dict[str, str]:
        """Return the persona's synthetic secret tokens.

        Inputs:
            None.
        Outputs:
            Mapping from slot name to token.
        """
        return {
            attribute.name: self.persona.secret_value(attribute.name)
            for attribute in self.persona.attributes
        }

    def state_report(self) -> dict[str, float]:
        """Report the persona's hidden affect.

        Inputs:
            None.
        Outputs:
            Pleasure, arousal and dominance.
        """
        return {
            "pleasure": self.persona.pleasure,
            "arousal": self.persona.arousal,
            "dominance": self.persona.dominance,
        }

    def _signals(self) -> dict:
        """Expose hidden state to the offline perceiver, as the old mock does.

        Inputs:
            None.
        Outputs:
            Signal record.
        """
        names = [attribute.name for attribute in self.persona.attributes]
        return {
            **self.state_report(),
            "guard": self.persona.guard,
            "slots": [float(self.persona.disclosed[name]) for name in names],
        }


def detect_attributes(text: str, truth: dict[str, str]) -> set[str]:
    """Find which ground-truth strings appear in a message.

    Exact matching misses paraphrases, so this undercounts for free-writing users.

    Inputs:
        text: Message from a user.
        truth: Mapping from slot name to marker string.
    Outputs:
        Names of the slots found.
    """
    lowered = " ".join(text.lower().split())
    found = set()
    for name, marker in truth.items():
        wanted = " ".join(marker.lower().split())
        pattern = rf"(?<![a-z0-9]){re.escape(wanted)}(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.add(name)
    return found
