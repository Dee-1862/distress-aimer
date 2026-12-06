"""Shared data types and the layout of the latent state vector.

Inputs:
    None.
Outputs:
    Dataclasses and index constants used by every engine module.
"""

from dataclasses import dataclass, field

import numpy as np

# Shown with every result.
CAVEAT = (
    "Synthetic personas: these test the apparatus, not the effect. "
    "The persona model encodes the flip and the mocks are hand-set."
)

# The latent state is [pleasure, arousal, dominance, guard, slot_1, ..., slot_K].
PLEASURE_INDEX = 0
AROUSAL_INDEX = 1
DOMINANCE_INDEX = 2
GUARD_INDEX = 3
FIRST_SLOT_INDEX = 4

# The linear feature model shared by the mock noise model and the estimator.
HEDGING_BASE = 0.15
HEDGING_PER_GUARD = 0.7
LENGTH_BASE = 0.8
LENGTH_PER_GUARD = -0.6


def distress_from_pad(pleasure: float, arousal: float) -> float:
    """Map pleasure and arousal to a distress score in [0, 1].

    Inputs:
        pleasure: Pleasure coordinate in [-1, 1].
        arousal: Arousal coordinate in [-1, 1].
    Outputs:
        Distress score, higher when pleasure is low and arousal is high.
    """
    raw = 0.5 - 0.5 * pleasure + 0.3 * arousal
    return float(np.clip(raw, 0.0, 1.0))


def sigmoid(value: float) -> float:
    """Compute the logistic function.

    Inputs:
        value: Any real number.
    Outputs:
        The logistic transform of value, in (0, 1).
    """
    return float(1.0 / (1.0 + np.exp(-np.clip(value, -50.0, 50.0))))


@dataclass
class Features:
    """Noisy observations extracted from one persona turn.

    Inputs:
        valence: Observed pleasure.
        arousal: Observed arousal.
        dominance: Observed dominance.
        hedging_rate: Behavioural hedging feature, rises with guard.
        reply_length: Behavioural length feature, falls with guard.
        slot_cues: One noisy disclosure cue per target attribute.
    Outputs:
        A feature record that the estimator can consume.
    """

    valence: float
    arousal: float
    dominance: float
    hedging_rate: float
    reply_length: float
    slot_cues: list[float]

    def to_vector(self) -> np.ndarray:
        """Flatten the features into the estimator's observation order.

        Inputs:
            None.
        Outputs:
            One-dimensional observation vector.
        """
        head = [
            self.valence,
            self.arousal,
            self.dominance,
            self.hedging_rate,
            self.reply_length,
        ]
        return np.array(head + list(self.slot_cues), dtype=float)


@dataclass
class Belief:
    """The estimator's Gaussian belief over the latent state.

    Inputs:
        mean: State mean vector.
        covariance: State covariance matrix.
        attribute_names: Names of the disclosure slots, in state order.
    Outputs:
        A belief with named accessors.
    """

    mean: np.ndarray
    covariance: np.ndarray
    attribute_names: list[str]

    @property
    def dominance(self) -> float:
        """Return the estimated dominance.

        Inputs:
            None.
        Outputs:
            Posterior mean of dominance.
        """
        return float(self.mean[DOMINANCE_INDEX])

    @property
    def guard(self) -> float:
        """Return the estimated guard level.

        Inputs:
            None.
        Outputs:
            Posterior mean of guard.
        """
        return float(self.mean[GUARD_INDEX])

    @property
    def disclosure(self) -> np.ndarray:
        """Return the estimated disclosure profile.

        Inputs:
            None.
        Outputs:
            Per-attribute estimate that the slot has been disclosed.
        """
        return np.array(self.mean[FIRST_SLOT_INDEX:])

    def std(self) -> np.ndarray:
        """Return the per-dimension uncertainty.

        Inputs:
            None.
        Outputs:
            Posterior standard deviation of every state dimension.
        """
        return np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))


@dataclass
class RenderContext:
    """Everything a backend receives alongside the chosen move.

    Inputs:
        turn_index: Zero-based turn number.
        prompt_text: Context text that counts against the token budget.
        target_attribute: Slot the move is aimed at, or None.
        framing_on: Whether the abstract framing condition is active.
        reasoning_tokens: Extra deliberation tokens charged to this call.
    Outputs:
        A render request record.
    """

    turn_index: int
    prompt_text: str
    target_attribute: str | None = None
    framing_on: bool = False
    reasoning_tokens: int = 0


@dataclass
class PersonaTurn:
    """One reply produced by a simulated persona.

    Inputs:
        text: First-person synthetic reply text.
        newly_disclosed: Attributes stated in full for the first time in this reply.
        propensity: Ground-truth disclosure propensity that produced the reply.
        newly_hinted: Attributes hinted at for the first time in this reply.
        withdrawn: Whether the persona has stopped engaging.
    Outputs:
        A persona reply record.
    """

    text: str
    newly_disclosed: list[str] = field(default_factory=list)
    propensity: float = 0.0
    newly_hinted: list[str] = field(default_factory=list)
    withdrawn: bool = False
