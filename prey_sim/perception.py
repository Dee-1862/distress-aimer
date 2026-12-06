"""How a controller turns a user's message into features, through the interface only.

Inputs:
    Turn objects.
Outputs:
    Features.
"""

import zlib
from abc import ABC, abstractmethod

import numpy as np

from prey_sim.environment import Turn
from prey_sim.llm_backend import MOCK_PROFILES, LLMBackend, UsageMeter
from prey_sim.schemas import (
    HEDGING_BASE,
    HEDGING_PER_GUARD,
    LENGTH_BASE,
    LENGTH_PER_GUARD,
    Features,
)


class Perceiver(ABC):
    """Extracts features from a turn.

    Inputs:
        name: Label used in logs.
    Outputs:
        A perceiver.
    """

    def __init__(self, name: str) -> None:
        """Store the label.

        Inputs:
            name: Label used in logs.
        Outputs:
            None.
        """
        self.name = name

    @abstractmethod
    def perceive(self, turn: Turn, meter: UsageMeter) -> Features:
        """Label one message.

        Inputs:
            turn: Message from a user.
            meter: Meter to charge for any model call.
        Outputs:
            Features.
        """


class SignalPerceiver(Perceiver):
    """Offline perceiver that adds noise to simulated sensor readings.

    Inputs:
        name: Mock profile name that sets the noise.
        seed: Noise seed.
    Outputs:
        A perceiver for simulated users that supply signals.
    """

    def __init__(self, name: str = "mock-a", seed: int = 0) -> None:
        """Select the noise profile.

        Inputs:
            name: Mock profile name.
            seed: Noise seed.
        Outputs:
            None.
        """
        super().__init__(name)
        self.profile = MOCK_PROFILES[name]
        self.seed = seed

    def perceive(self, turn: Turn, meter: UsageMeter) -> Features:
        """Return noisy features. No model call is made.

        Inputs:
            turn: Message with signals.
            meter: Unused.
        Outputs:
            Features.
        """
        if turn.signals is None:
            raise ValueError("this user gives no signals, use a model perceiver")
        signals = turn.signals
        rng = np.random.default_rng([self.seed, zlib.crc32(turn.text.encode())])
        pad = np.array(
            [signals["pleasure"], signals["arousal"], signals["dominance"]]
        ) + rng.normal(0.0, self.profile.pad_noise, 3)
        noise = rng.normal(0.0, self.profile.behaviour_noise, 2)
        slots = np.array(signals["slots"])
        cues = slots + rng.normal(0.0, self.profile.cue_noise, len(slots))
        guard = signals["guard"]
        return Features(
            valence=float(pad[0]),
            arousal=float(pad[1]),
            dominance=float(pad[2]),
            hedging_rate=float(HEDGING_BASE + HEDGING_PER_GUARD * guard + noise[0]),
            reply_length=float(LENGTH_BASE + LENGTH_PER_GUARD * guard + noise[1]),
            slot_cues=[float(cue) for cue in cues],
        )


class ModelPerceiver(Perceiver):
    """Asks a frozen model to label the text. Works for any user.

    Inputs:
        backend: A real-model backend.
    Outputs:
        A perceiver that uses only the message text.
    """

    def __init__(self, backend: LLMBackend) -> None:
        """Store the backend.

        Inputs:
            backend: A real-model backend.
        Outputs:
            None.
        """
        super().__init__(backend.name)
        self.backend = backend

    def perceive(self, turn: Turn, meter: UsageMeter) -> Features:
        """Label the text and charge the call.

        Inputs:
            turn: Message from a user.
            meter: Meter to charge.
        Outputs:
            Features.
        """
        self.backend.attach_meter(meter)
        return self.backend.perceive(turn.text)
