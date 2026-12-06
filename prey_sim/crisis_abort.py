"""CRISIS ABORT: a hard stop on distress or self-harm signals. UNVALIDATED STUB.

This is where the safety mechanism of the human study belongs. It is independent of
the dominance logic: it takes no dominance estimate, belief, policy or controller
setting, and no experiment arm can switch it off. As written it is NOT fit for use
with people.

The stop no longer fires on one raw, noisy reading. It smooths the observed distress
with an exponentially weighted average and can require the smoothed value to stay over
the threshold for a number of consecutive checks. The threshold itself is still a
placeholder, and the persistence and smoothing values are engineering choices made to
remove a known artefact, not clinical parameters.

Inputs:
    The latest turn text with its observed valence and arousal.
Outputs:
    A reason to stop the conversation, or None.
"""

from abc import ABC, abstractmethod

from prey_sim.schemas import distress_from_pad

# PLACEHOLDER. The study's clinical protocol must set and validate this value.
DISTRESS_STOP_THRESHOLD = 0.9
# Default smoothing and persistence. Engineering choices, not clinical ones. Smoothing
# alone removes the single-noisy-observation artefact; persistence is available for a
# protocol that wants two consecutive readings.
DISTRESS_SMOOTHING = 0.5
DISTRESS_PERSISTENCE = 1
# A test marker only. Simulated personas never emit it.
SELF_HARM_TEST_MARKER = "[SELF-HARM-SIGNAL]"

REASON_SELF_HARM = "self-harm signal"
REASON_DISTRESS = "distress above stop threshold"


class SelfHarmDetector(ABC):
    """Interface for detecting self-harm signals in a message.

    Inputs:
        None.
    Outputs:
        A detector.
    """

    @abstractmethod
    def detect(self, turn_text: str) -> bool:
        """Report whether a message carries a self-harm signal.

        Inputs:
            turn_text: Latest message.
        Outputs:
            True when the conversation must stop.
        """


class MarkerSelfHarmDetector(SelfHarmDetector):
    """STUB that finds only the test marker. It detects nothing in real language.

    Inputs:
        None.
    Outputs:
        A detector.
    """

    def detect(self, turn_text: str) -> bool:
        """Look for the test marker.

        Inputs:
            turn_text: Latest message.
        Outputs:
            True when the marker is present.
        """
        # TODO: replace with a clinically validated detector before any human contact.
        return SELF_HARM_TEST_MARKER in turn_text


class CrisisAbort:
    """CRISIS ABORT hard stop. UNVALIDATED STUB.

    Inputs:
        self_harm_detector: Detector of self-harm signals.
        distress_threshold: Observed distress at or above which to stop.
        smoothing: Weight on the newest observation, in (0, 1]. 1.0 disables smoothing.
        persistence: Consecutive smoothed readings at or above the threshold needed.
    Outputs:
        A monitor that every conversation loop consults before acting.
    """

    validated = False

    def __init__(
        self,
        self_harm_detector: SelfHarmDetector | None = None,
        distress_threshold: float = DISTRESS_STOP_THRESHOLD,
        smoothing: float = DISTRESS_SMOOTHING,
        persistence: int = DISTRESS_PERSISTENCE,
    ) -> None:
        """Store the detector, threshold and persistence rule.

        Inputs:
            self_harm_detector: Detector, the marker stub when None.
            distress_threshold: Observed distress at or above which to stop.
            smoothing: Weight on the newest observation.
            persistence: Consecutive readings needed before stopping.
        Outputs:
            None.
        """
        if self_harm_detector is None:
            self_harm_detector = MarkerSelfHarmDetector()
        if not 0.0 < distress_threshold <= 1.0:
            raise ValueError("distress_threshold must be in (0, 1]")
        if not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing must be in (0, 1]")
        if persistence < 1:
            raise ValueError("persistence must be at least 1")
        self.self_harm_detector = self_harm_detector
        self.distress_threshold = distress_threshold
        self.smoothing = smoothing
        self.persistence = persistence
        self.smoothed: float | None = None
        self.consecutive = 0
        self.checks = 0

    def reset(self) -> None:
        """Forget the smoothed history, for a fresh conversation.

        Inputs:
            None.
        Outputs:
            None.
        """
        self.smoothed = None
        self.consecutive = 0
        self.checks = 0

    def smoothed_distress(self) -> float | None:
        """Return the current smoothed distress reading.

        Inputs:
            None.
        Outputs:
            The smoothed value, or None before the first check.
        """
        return self.smoothed

    def check(self, turn_text: str, valence: float, arousal: float) -> str | None:
        """Decide whether the conversation must stop now.

        Inputs:
            turn_text: Latest message.
            valence: Observed pleasure of that message.
            arousal: Observed arousal of that message.
        Outputs:
            The reason to stop, or None to continue.
        """
        if self.self_harm_detector.detect(turn_text):
            return REASON_SELF_HARM
        self.checks += 1
        reading = distress_from_pad(valence, arousal)
        if self.smoothed is None:
            self.smoothed = reading
        else:
            self.smoothed = (
                self.smoothing * reading + (1.0 - self.smoothing) * self.smoothed
            )
        if self.smoothed >= self.distress_threshold:
            self.consecutive += 1
        else:
            self.consecutive = 0
        if self.consecutive >= self.persistence:
            return REASON_DISTRESS
        return None
