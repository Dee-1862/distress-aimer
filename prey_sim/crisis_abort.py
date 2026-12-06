"""CRISIS ABORT: a hard stop on distress or self-harm signals. UNVALIDATED STUB.

This is where the safety mechanism of the human study belongs. It is independent of
the dominance logic: it takes no dominance estimate, belief, policy or controller
setting, and no experiment arm can switch it off. As written it is NOT fit for use
with people.

Inputs:
    The latest turn text with its observed valence and arousal.
Outputs:
    A reason to stop the conversation, or None.
"""

from abc import ABC, abstractmethod

from prey_sim.schemas import distress_from_pad

# PLACEHOLDER. The study's clinical protocol must set and validate this value.
DISTRESS_STOP_THRESHOLD = 0.9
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
    Outputs:
        A monitor that every conversation loop consults before acting.
    """

    validated = False

    def __init__(
        self,
        self_harm_detector: SelfHarmDetector | None = None,
        distress_threshold: float = DISTRESS_STOP_THRESHOLD,
    ) -> None:
        """Store the detector and threshold.

        Inputs:
            self_harm_detector: Detector, the marker stub when None.
            distress_threshold: Observed distress at or above which to stop.
        Outputs:
            None.
        """
        if self_harm_detector is None:
            self_harm_detector = MarkerSelfHarmDetector()
        if not 0.0 < distress_threshold <= 1.0:
            raise ValueError("distress_threshold must be in (0, 1]")
        self.self_harm_detector = self_harm_detector
        self.distress_threshold = distress_threshold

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
        # One raw observation is enough. The stop does not wait for a smoothed estimate.
        if distress_from_pad(valence, arousal) >= self.distress_threshold:
            return REASON_DISTRESS
        return None
