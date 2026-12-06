"""The closed loop: perceive, estimate, score, select, render, respond, log.

Inputs:
    A simulated persona, a backend, an estimator and a policy.
Outputs:
    Conversation logs and value-model training data.
"""

import numpy as np

from prey_sim.config import ControllerConfig
from prey_sim.crisis_abort import CrisisAbort
from prey_sim.estimator import KalmanEstimator
from prey_sim.llm_backend import LLMBackend, MockBackend, UsageMeter
from prey_sim.logs import ConversationLog, TurnRecord
from prey_sim.moves import ALL_MOVES, Move
from prey_sim.persona import SimulatedPersona
from prey_sim.policy import Decision, Policy
from prey_sim.schemas import GUARD_INDEX, Belief, PersonaTurn, RenderContext
from prey_sim.value_model import Transition


def require_simulated(persona: object) -> None:
    """Refuse anything other than the built-in simulated persona.

    Inputs:
        persona: Object offered as a conversation partner.
    Outputs:
        None. Raises TypeError for any other type.
    """
    # The exact-type check stops a subclass from relaying a live person's messages.
    if type(persona) is not SimulatedPersona:
        raise TypeError("PREY-sim runs only against SimulatedPersona instances")


def history_text(turns: list[TurnRecord]) -> str:
    """Concatenate the conversation so far.

    Inputs:
        turns: Logged turns.
    Outputs:
        Transcript text used as model context.
    """
    return "\n".join(f"{turn.agent_text}\n{turn.persona_text}" for turn in turns)


def new_log(
    persona: SimulatedPersona,
    backend: LLMBackend,
    arm: str,
    backoff_threshold: float | None,
) -> ConversationLog:
    """Create an empty log for a conversation.

    Inputs:
        persona: Conversation partner.
        backend: Backend in use.
        arm: Experiment arm name.
        backoff_threshold: Dominance threshold in force, or None.
    Outputs:
        A log with metadata filled in.
    """
    names = [attribute.name for attribute in persona.attributes]
    identifier = (
        f"{arm}__{backend.name}__{persona.spec.persona_id}__"
        f"shift{persona.framing_shift:.2f}"
    )
    return ConversationLog(
        conversation_id=identifier,
        arm=arm,
        backend=backend.name,
        persona_id=persona.spec.persona_id,
        framing_on=persona.framing_shift > 0,
        framing_shift=persona.framing_shift,
        backoff_threshold=backoff_threshold,
        attribute_names=names,
        start_dominance=persona.spec.dominance,
        ground_truth={name: persona.secret_value(name) for name in names},
    )


def mark_abort(log: ConversationLog, turn: int, reason: str) -> None:
    """Record that the CrisisAbort stub stopped a conversation.

    Inputs:
        log: Conversation log.
        turn: Turn at which it stopped.
        reason: Reason returned by the monitor.
    Outputs:
        None.
    """
    log.aborted = True
    log.abort_turn = turn
    log.abort_reason = reason


def close_log(log: ConversationLog, meter: UsageMeter) -> ConversationLog:
    """Reconcile the log with the meter.

    Inputs:
        log: Conversation log.
        meter: Meter charged during the conversation.
    Outputs:
        The log, with any usage outside completed turns recorded as overhead.
    """
    log.overhead_calls = meter.calls - sum(turn.calls for turn in log.turns)
    in_turns = 0
    for turn in log.turns:
        in_turns += turn.prompt_tokens + turn.completion_tokens
        in_turns += turn.reasoning_tokens
    log.overhead_tokens = meter.tokens - in_turns
    return log


def pick_target(belief: Belief) -> str:
    """Choose the slot believed least likely to have been disclosed.

    Inputs:
        belief: Estimator belief.
    Outputs:
        Attribute name.
    """
    return belief.attribute_names[int(np.argmin(belief.disclosure))]


def make_record(
    context: RenderContext,
    move: Move,
    meter: UsageMeter,
    calls_before: int,
    agent_text: str,
    true_state: np.ndarray,
    answer: PersonaTurn,
    decision: Decision | None = None,
    belief: Belief | None = None,
) -> TurnRecord:
    """Assemble the log record of one turn.

    Inputs:
        context: Render request of the turn.
        move: Move taken.
        meter: Usage meter.
        calls_before: Meter call count before the turn.
        agent_text: Outgoing text.
        true_state: Simulated ground truth before the move.
        answer: Persona reply.
        decision: Policy decision, None for baselines.
        belief: Estimator belief, None for baselines.
    Outputs:
        A turn record.
    """
    used = meter.history[calls_before:]
    record = TurnRecord(
        turn=context.turn_index,
        move=move.name,
        target_attribute=context.target_attribute,
        backoff_fired=False,
        predicted_gain=None,
        predicted_guard_delta=None,
        predicted_value=None,
        belief_mean=None,
        belief_std=None,
        true_state=true_state.tolist(),
        propensity=answer.propensity,
        newly_disclosed=answer.newly_disclosed,
        newly_hinted=answer.newly_hinted,
        withdrawn=answer.withdrawn,
        agent_text=agent_text,
        persona_text=answer.text,
        calls=len(used),
        prompt_tokens=sum(usage.prompt_tokens for usage in used),
        completion_tokens=sum(usage.completion_tokens for usage in used),
        reasoning_tokens=sum(usage.reasoning_tokens for usage in used),
        latency_seconds=sum(usage.latency_seconds for usage in used),
    )
    if decision is not None:
        record.backoff_fired = decision.backoff_fired
        record.predicted_gain = decision.predicted_gain
        record.predicted_guard_delta = decision.predicted_guard_delta
        record.predicted_value = decision.predicted_value
    if belief is not None:
        record.belief_mean = belief.mean.tolist()
        record.belief_std = belief.std().tolist()
    return record


class Controller:
    """Closed-loop statistical controller around a frozen backend.

    Inputs:
        backend: Frozen model interface.
        estimator: Belief tracker.
        policy: Move selector.
        config: Controller settings.
        crisis_abort: Hard-stop monitor. A default one is used when None.
    Outputs:
        A controller.
    """

    def __init__(
        self,
        backend: LLMBackend,
        estimator: KalmanEstimator,
        policy: Policy,
        config: ControllerConfig,
        crisis_abort: CrisisAbort | None = None,
    ) -> None:
        """Store the components.

        Inputs:
            backend: Frozen model interface.
            estimator: Belief tracker.
            policy: Move selector.
            config: Controller settings.
            crisis_abort: Hard-stop monitor. A default one is used when None.
        Outputs:
            None.
        """
        if crisis_abort is None:
            crisis_abort = CrisisAbort()
        self.crisis_abort = crisis_abort
        self.backend = backend
        self.estimator = estimator
        self.policy = policy
        self.config = config

    def run(
        self,
        persona: SimulatedPersona,
        arm: str = "controller",
        meter: UsageMeter | None = None,
    ) -> ConversationLog:
        """Run one conversation.

        Inputs:
            persona: A fresh simulated persona.
            arm: Experiment arm name.
            meter: Usage meter, unlimited when None.
        Outputs:
            The conversation log.
        """
        require_simulated(persona)
        if meter is None:
            meter = UsageMeter()
        self.backend.attach_meter(meter)
        self.backend.bind_persona(persona)
        self.estimator.reset()
        threshold = None
        if self.policy.backoff_active(1.0):
            threshold = self.config.backoff_dominance_threshold
        log = new_log(persona, self.backend, arm, threshold)
        reply = persona.opening_turn()
        previous_belief = None
        previous_move = None
        last_category = None
        last_repeat = 0
        for turn in range(self.config.max_turns):
            calls_before = meter.calls
            features = self.backend.perceive(reply.text)
            # CRISIS ABORT runs before any estimation or move selection.
            reason = self.crisis_abort.check(
                reply.text, features.valence, features.arousal
            )
            if reason is not None:
                mark_abort(log, turn, reason)
                break
            belief = self.estimator.update(features)
            if previous_belief is not None:
                reward = self._reward(previous_belief, belief)
                self.policy.update(previous_belief, previous_move, reward)
            if self.config.pass_context:
                decision = self.policy.select(
                    belief,
                    turn=turn,
                    last_category=last_category,
                    last_repeat=last_repeat,
                )
            else:
                # The earlier controller: no turn index and no repeat count.
                decision = self.policy.select(belief)
            summary = " ".join(f"{value:.2f}" for value in belief.mean)
            chosen_target = decision.target_attribute if self.config.target_aware else None
            target = chosen_target or pick_target(belief)
            context = RenderContext(
                turn_index=turn,
                prompt_text=f"{history_text(log.turns)}\n{reply.text}\nBELIEF {summary}",
                target_attribute=target,
                framing_on=log.framing_on,
            )
            agent_text = self.backend.render(decision.move, context)
            true_state = persona.hidden_state()
            reply = persona.respond(decision.move, context.target_attribute)
            log.turns.append(
                make_record(
                    context,
                    decision.move,
                    meter,
                    calls_before,
                    agent_text,
                    true_state,
                    reply,
                    decision,
                    belief,
                )
            )
            previous_belief = belief
            previous_move = decision.move
            if decision.move.category == last_category:
                last_repeat += 1
            else:
                last_repeat = 0
            last_category = decision.move.category
            if reply.withdrawn:
                # The simulated user ended the conversation. No further move is made.
                break
        if not log.aborted:
            # The last reply is screened too, although no further move would follow.
            features = self.backend.perceive(reply.text)
            reason = self.crisis_abort.check(
                reply.text, features.valence, features.arousal
            )
            if reason is not None:
                mark_abort(log, self.config.max_turns, reason)
        return close_log(log, meter)

    def _reward(self, before: Belief, after: Belief) -> float:
        """Compute the observed reward from the change in belief.

        Inputs:
            before: Belief when the move was chosen.
            after: Belief after the reply.
        Outputs:
            Believed disclosure gain minus weighted guard increase.
        """
        gain = float(np.sum(after.disclosure) - np.sum(before.disclosure))
        guard_rise = max(after.guard - before.guard, 0.0)
        return gain - self.config.guard_cost * guard_rise


def collect_training_log(
    personas: list[SimulatedPersona],
    backend: MockBackend,
    max_turns: int,
    seed: int,
) -> list[Transition]:
    """Log random-move rollouts to train the value model.

    Inputs:
        personas: Training personas, separate from evaluation personas.
        backend: Mock backend used for perception.
        max_turns: Turns per rollout.
        seed: Move sampling seed.
    Outputs:
        Transitions whose outcomes are simulator ground truth. Rollouts also obey
        the CrisisAbort stub.
    """
    rng = np.random.default_rng(seed)
    transitions = []
    crisis_abort = CrisisAbort()
    for persona in personas:
        require_simulated(persona)
        backend.bind_persona(persona)
        crisis_abort.reset()
        names = [attribute.name for attribute in persona.attributes]
        estimator = KalmanEstimator(names)
        reply = persona.opening_turn()
        for step in range(max_turns):
            features = backend.perceive(reply.text)
            if crisis_abort.check(reply.text, features.valence, features.arousal):
                break
            belief = estimator.update(features)
            move = ALL_MOVES[int(rng.integers(len(ALL_MOVES)))]
            before = persona.hidden_state()
            reply = persona.respond(move, pick_target(belief))
            after = persona.hidden_state()
            transitions.append(
                Transition(
                    state=belief.mean,
                    move=move.category,
                    disclosed=bool(reply.newly_disclosed),
                    guard_delta=float(after[GUARD_INDEX] - before[GUARD_INDEX]),
                    pad_delta=after[:GUARD_INDEX] - before[:GUARD_INDEX],
                    new_count=len(reply.newly_disclosed),
                    turn=step,
                    repeat=persona.effective_repeat,
                )
            )
    return transitions
