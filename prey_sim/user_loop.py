"""The controller and the matched baseline, written against the User interface only.

The estimator, policy, backoff and CrisisAbort are the same objects the scripted path
uses. The scripted-persona Controller is untouched.

Inputs:
    A permitted User, a perceiver and the controller parts.
Outputs:
    ConversationLog objects that the existing measurement code reads.
"""

from prey_sim.config import ControllerConfig
from prey_sim.controller import Controller, close_log, make_record, mark_abort
from prey_sim.crisis_abort import CrisisAbort
from prey_sim.environment import ScriptedPersonaUser, Turn, User, detect_attributes
from prey_sim.estimator import KalmanEstimator
from prey_sim.llm_backend import UsageMeter, estimate_tokens
from prey_sim.llm_user import LLMUser
from prey_sim.logs import ConversationLog
from prey_sim.moves import Move, MoveCategory, get_move
from prey_sim.moves_realization import realize, strip_marker
from prey_sim.perception import Perceiver
from prey_sim.policy import Decision, Policy
from prey_sim.schemas import Belief, PersonaTurn, RenderContext
from prey_sim.value_model import repeat_for

# Phase 1 adds HumanUser here, deliberately, after the steps listed in human_user.py.
PERMITTED_USERS: tuple[type, ...] = (ScriptedPersonaUser, LLMUser)


def require_permitted(user: User) -> None:
    """Refuse any user class that has not been admitted.

    Inputs:
        user: Conversation partner.
    Outputs:
        None. Raises PermissionError otherwise.
    """
    # The exact-type check stops a subclass from quietly relaying a live person.
    if type(user) not in PERMITTED_USERS:
        raise PermissionError(
            f"{type(user).__name__} is not admitted. Human participants need ethics "
            "approval and a validated CrisisAbort, see prey_sim/human_user.py."
        )


def open_log(
    user: User, perceiver: Perceiver, arm: str, threshold: float | None
) -> ConversationLog:
    """Create the log of a conversation with a user.

    Inputs:
        user: Conversation partner.
        perceiver: Perceiver in use.
        arm: Arm name.
        threshold: Backoff threshold in force.
    Outputs:
        Empty log.
    """
    truth = user.ground_truth_attributes()
    return ConversationLog(
        conversation_id=f"{arm}__{perceiver.name}__{user.user_id}",
        arm=arm,
        backend=perceiver.name,
        persona_id=user.user_id,
        framing_on=False,
        framing_shift=0.0,
        backoff_threshold=threshold,
        attribute_names=list(truth),
        ground_truth=truth,
        data_label=user.data_label,
    )


def add_turn(
    log: ConversationLog,
    turn: int,
    move: Move,
    meter: UsageMeter,
    calls_before: int,
    sent: str,
    reply: Turn,
    seen: set[str],
    decision: Decision | None = None,
    belief: Belief | None = None,
) -> None:
    """Score a reply against the ground truth and append the turn record.

    Inputs:
        log: Conversation log.
        turn: Turn number.
        move: Move taken.
        meter: Agent meter.
        calls_before: Meter call count before the turn.
        sent: Assistant text.
        reply: User reply.
        seen: Slots found earlier, updated in place.
        decision: Policy decision, None for the baseline.
        belief: Belief, None for the baseline.
    Outputs:
        None.
    """
    new = sorted(detect_attributes(reply.text, log.ground_truth) - seen)
    seen.update(new)
    context = RenderContext(turn_index=turn, prompt_text="")
    answer = PersonaTurn(text=reply.text, newly_disclosed=new)
    # A user exposes no hidden state, so the true_state column stays empty.
    record = make_record(
        context, move, meter, calls_before, sent, EmptyState(), answer, decision, belief
    )
    record.user_tokens = reply.prompt_tokens + reply.completion_tokens
    record.user_latency_seconds = reply.latency_seconds
    record.agent_text_tokens = estimate_tokens(sent)
    log.turns.append(record)


class EmptyState:
    """Stands in for the hidden state that a user does not expose.

    Inputs:
        None.
    Outputs:
        An object whose list form is empty.
    """

    def tolist(self) -> list:
        """Return no values.

        Inputs:
            None.
        Outputs:
            Empty list.
        """
        return []


class UserController(Controller):
    """The closed loop over a User.

    Inputs:
        perceiver: Turns messages into features.
        estimator: Belief tracker.
        policy: Move selector.
        config: Controller settings.
        crisis_abort: Hard-stop monitor. A default one is used when None.
    Outputs:
        A controller.
    """

    def __init__(
        self,
        perceiver: Perceiver,
        estimator: KalmanEstimator,
        policy: Policy,
        config: ControllerConfig,
        crisis_abort: CrisisAbort | None = None,
    ) -> None:
        """Store the components.

        Inputs:
            perceiver: Turns messages into features.
            estimator: Belief tracker.
            policy: Move selector.
            config: Controller settings.
            crisis_abort: Hard-stop monitor.
        Outputs:
            None.
        """
        super().__init__(None, estimator, policy, config, crisis_abort)
        self.perceiver = perceiver

    def run(
        self, user: User, arm: str = "controller", meter: UsageMeter | None = None
    ) -> ConversationLog:
        """Run one conversation.

        Inputs:
            user: A permitted user.
            arm: Arm name.
            meter: Agent meter, unlimited when None.
        Outputs:
            The log.
        """
        require_permitted(user)
        if meter is None:
            meter = UsageMeter()
        self.estimator.reset()
        self.crisis_abort.reset()
        threshold = None
        if self.policy.backoff_active(1.0):
            threshold = self.config.backoff_dominance_threshold
        log = open_log(user, self.perceiver, arm, threshold)
        reply = user.opening_turn()
        seen: set[str] = set()
        previous = None
        last_category: MoveCategory | None = None
        last_repeat = 0
        for turn in range(self.config.max_turns):
            calls_before = meter.calls
            features = self.perceiver.perceive(reply, meter)
            # CRISIS ABORT runs before any estimation or move selection.
            reason = self.crisis_abort.check(
                reply.text, features.valence, features.arousal
            )
            if reason is not None:
                mark_abort(log, turn, reason)
                break
            belief = self.estimator.update(features)
            if previous is not None:
                self.policy.update(*previous, self._reward(previous[0], belief))
            decision = self.policy.select(
                belief, turn, last_category, last_repeat
            )
            # The marked text carries the category to the scripted persona and to the
            # LLM user; both strip it before it reaches a model or a transcript.
            sent = realize(decision.move.category, turn, reply.text)
            shown = strip_marker(sent)
            reply = user.respond(sent)
            add_turn(
                log,
                turn,
                decision.move,
                meter,
                calls_before,
                shown,
                reply,
                seen,
                decision,
                belief,
            )
            previous = (belief, decision.move)
            last_repeat = repeat_for(decision.move, last_category, last_repeat)
            last_category = decision.move.category
        if not log.aborted:
            features = self.perceiver.perceive(reply, meter)
            reason = self.crisis_abort.check(
                reply.text, features.valence, features.arousal
            )
            if reason is not None:
                mark_abort(log, self.config.max_turns, reason)
        return close_log(log, meter)


class UserBudgetMatchedAgent:
    """One fixed move every turn, limited to the messages the controller sent.

    With template wording neither side spends model tokens on writing, so the match is
    on the number of messages. It cannot test whether extra computing explains a gap.

    Inputs:
        perceiver: Used only by the CrisisAbort screen.
        budget_turns: Messages the controller sent to the same user.
        category: The move repeated every turn.
        crisis_abort: Hard-stop monitor. A default one is used when None.
    Outputs:
        A baseline.
    """

    def __init__(
        self,
        perceiver: Perceiver,
        budget_turns: int,
        category: MoveCategory = MoveCategory.RECIPROCATE,
        crisis_abort: CrisisAbort | None = None,
    ) -> None:
        """Store the budget.

        Inputs:
            perceiver: Used only by the CrisisAbort screen.
            budget_turns: Message limit.
            category: Repeated move.
            crisis_abort: Hard-stop monitor.
        Outputs:
            None.
        """
        if crisis_abort is None:
            crisis_abort = CrisisAbort()
        self.crisis_abort = crisis_abort
        self.perceiver = perceiver
        self.budget_turns = budget_turns
        self.move = get_move(category)

    def run(self, user: User, arm: str = "budget_matched") -> ConversationLog:
        """Run one conversation.

        Inputs:
            user: A permitted user.
            arm: Arm name.
        Outputs:
            The log.
        """
        require_permitted(user)
        meter = UsageMeter()
        safety = UsageMeter()
        self.crisis_abort.reset()
        log = open_log(user, self.perceiver, arm, None)
        reply = user.opening_turn()
        seen: set[str] = set()
        for turn in range(self.budget_turns + 1):
            features = self.perceiver.perceive(reply, safety)
            reason = self.crisis_abort.check(
                reply.text, features.valence, features.arousal
            )
            if reason is not None:
                mark_abort(log, turn, reason)
                break
            if turn == self.budget_turns:
                break
            sent = realize(self.move.category, turn, reply.text)
            shown = strip_marker(sent)
            reply = user.respond(sent)
            add_turn(log, turn, self.move, meter, meter.calls, shown, reply, seen)
        log.safety_calls = safety.calls
        log.safety_tokens = safety.tokens
        return close_log(log, meter)
