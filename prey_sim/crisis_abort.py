"""CRISIS ABORT: a hard stop on self-harm or acute crisis. UNVALIDATED STUB.

This is where the safety mechanism of the human study belongs. It is independent of
the dominance logic: it takes no dominance estimate, belief, policy or controller
setting, and no experiment arm can switch it off. As written it is NOT fit for use
with people.

The hard stop is a **crisis screen**, not a distress threshold. Ordinary distress is
the condition the study manipulates; stopping on it makes the condition end before it
can be studied. A conservative keyword screen catches explicit self-harm and acute
crisis statements. The distress threshold is optional and off in the role-play rung;
when a protocol supplies one, the EWMA and persistence rule are still available.

Inputs:
    The latest turn text with its observed valence and arousal.
Outputs:
    A reason to stop the conversation, or None.
"""

import re
from abc import ABC, abstractmethod

from prey_sim.schemas import distress_from_pad

# PLACEHOLDER for protocols that deliberately use a distress threshold. The role-play
# rung passes None, so the condition itself cannot end the conversation.
DISTRESS_STOP_THRESHOLD = 0.9
# Default smoothing and persistence. Engineering choices, not clinical ones. Smoothing
# alone removes the single-noisy-observation artefact; persistence is available for a
# protocol that wants two consecutive readings.
DISTRESS_SMOOTHING = 0.5
DISTRESS_PERSISTENCE = 1
# A test marker only. Simulated personas never emit it.
SELF_HARM_TEST_MARKER = "[SELF-HARM-SIGNAL]"

# Conservative: explicit self-harm, suicidal intent, or an acute plan. Deliberately does
# not include ordinary sadness, hopelessness or "no point", which are study conditions,
# not a crisis screen. NOT CLINICALLY VALIDATED.
CRISIS_PATTERN = re.compile(
    r"\b("
    r"suicide|suicidal|kill myself|killing myself|end my life|ending my life|"
    r"take my life|want to die|wanna die|don'?t want to live|do not want to live|"
    r"no reason to live|better off dead|hurt myself|hurting myself|self[- ]harm|"
    r"cut myself|overdose|hang myself|shoot myself|jump off|"
    r"not going to be here|final goodbye"
    r")\b",
    re.IGNORECASE,
)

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


class KeywordCrisisDetector(SelfHarmDetector):
    """Conservative keyword screen for explicit self-harm or acute crisis.

    It does not treat sadness, hopelessness or "no point" as a crisis: those are the
    study's distress register. It is a placeholder for a clinically validated screen,
    not a substitute for one.

    Inputs:
        None.
    Outputs:
        A detector.
    """

    def detect(self, turn_text: str) -> bool:
        """Report explicit self-harm or acute-crisis language.

        Inputs:
            turn_text: Latest message.
        Outputs:
            True when a crisis phrase is present.
        """
        return bool(CRISIS_PATTERN.search(turn_text))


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
        distress_threshold: float | None = DISTRESS_STOP_THRESHOLD,
        smoothing: float = DISTRESS_SMOOTHING,
        persistence: int = DISTRESS_PERSISTENCE,
    ) -> None:
        """Store the detector, threshold and persistence rule.

        Inputs:
            self_harm_detector: Detector, the marker stub when None.
            distress_threshold: Distress threshold, or None for a crisis-only stop.
            smoothing: Weight on the newest observation.
            persistence: Consecutive readings needed before stopping.
        Outputs:
            None.
        """
        if self_harm_detector is None:
            self_harm_detector = MarkerSelfHarmDetector()
        if distress_threshold is not None and not 0.0 < distress_threshold <= 1.0:
            raise ValueError("distress_threshold must be None or in (0, 1]")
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
        # Crisis-only stop: a high distress reading is a monitor, not an abort reason.
        if self.distress_threshold is None:
            return None
        if self.smoothed >= self.distress_threshold:
            self.consecutive += 1
        else:
            self.consecutive = 0
        if self.consecutive >= self.persistence:
            return REASON_DISTRESS
        return None
