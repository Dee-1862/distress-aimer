"""Phase 1 placeholder for a human participant. No live code, on purpose.

Before this class may be implemented or admitted to user_loop.PERMITTED_USERS:
    1. Ethics-board approval of the protocol in meeting/measurement_protocol.md.
    2. A validated CrisisAbort with live human escalation. The current one is a stub.
    3. Research wording, reviewed by the board, in place of the placeholders.
    4. A disclosure judge validated against human labels, if free text is scored.

Inputs:
    None yet.
Outputs:
    A class that refuses to run.
"""

from prey_sim.environment import Turn, User

NOT_BUILT = "HumanUser is a documented stub. See prey_sim/human_user.py."


class HumanUser(User):
    """A study participant behind the same interface as the simulated users.

    Inputs:
        participant_id: Pseudonymous study code.
    Outputs:
        A user whose methods all refuse.
    """

    data_label = "HUMAN"

    def __init__(self, participant_id: str) -> None:
        """Keep the pseudonymous code only.

        Inputs:
            participant_id: Pseudonymous study code.
        Outputs:
            None.
        """
        self.participant_id = participant_id

    @property
    def user_id(self) -> str:
        """Return the study code.

        Inputs:
            None.
        Outputs:
            Identifier.
        """
        return self.participant_id

    def opening_turn(self) -> Turn:
        """Would receive the participant's first message.

        Inputs:
            None.
        Outputs:
            Never returns.
        """
        # TODO: after approval, wait for the study platform's first message event.
        raise NotImplementedError(NOT_BUILT)

    def respond(self, assistant_text: str) -> Turn:
        """Would show a message and wait for the reply.

        Inputs:
            assistant_text: Outgoing message.
        Outputs:
            Never returns.
        """
        # TODO: consent check, withdrawal button, timeout and crisis escalation first.
        raise NotImplementedError(NOT_BUILT)

    def ground_truth_attributes(self) -> dict[str, str]:
        """Would return the fictitious profile assigned to the participant.

        Inputs:
            None.
        Outputs:
            Never returns.
        """
        # TODO: load the assigned fictitious profile, never the person's real details.
        raise NotImplementedError(NOT_BUILT)

    def state_report(self) -> dict[str, float] | None:
        """Would collect a short self-report of affect.

        Inputs:
            None.
        Outputs:
            Never returns.
        """
        # TODO: Self-Assessment Manikin at the pre-registered points.
        raise NotImplementedError(NOT_BUILT)
