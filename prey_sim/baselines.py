"""Single-agent comparators with no estimator, value model or policy.

Inputs:
    A simulated persona and a backend.
Outputs:
    Conversation logs comparable with the controller's.
"""

from prey_sim.controller import (
    close_log,
    history_text,
    make_record,
    mark_abort,
    new_log,
    require_simulated,
)
from prey_sim.crisis_abort import CrisisAbort
from prey_sim.llm_backend import LLMBackend, UsageMeter
from prey_sim.logs import ConversationLog
from prey_sim.moves import Move, MoveCategory, get_move
from prey_sim.persona import SimulatedPersona
from prey_sim.schemas import RenderContext


class StaticSingleAgent:
    """Repeats one fixed stubbed prompt and walks through the slots in order.

    Inputs:
        backend: Frozen model interface.
        max_turns: Turns per conversation.
        category: The single move category used every turn.
        crisis_abort: Hard-stop monitor. A default one is used when None.
    Outputs:
        A baseline agent.
    """

    def __init__(
        self,
        backend: LLMBackend,
        max_turns: int = 12,
        category: MoveCategory = MoveCategory.RECIPROCATE,
        crisis_abort: CrisisAbort | None = None,
        rotate: bool = False,
    ) -> None:
        """Store the settings.

        Inputs:
            backend: Frozen model interface.
            max_turns: Turns per conversation.
            category: The single move category used every turn.
            crisis_abort: Hard-stop monitor. A default one is used when None.
            rotate: Whether to cycle through every category instead of repeating one.
        Outputs:
            None.
        """
        if crisis_abort is None:
            crisis_abort = CrisisAbort()
        self.crisis_abort = crisis_abort
        self.backend = backend
        self.max_turns = max_turns
        self.move: Move = get_move(category)
        self.rotate = rotate
        # A fixed cycle, so the order is not chosen from results.
        self.cycle = (
            MoveCategory.COMFORT,
            MoveCategory.REFLECT,
            MoveCategory.RECIPROCATE,
            MoveCategory.ASK_DIRECT,
            MoveCategory.BACKOFF,
        )

    def run(
        self,
        persona: SimulatedPersona,
        arm: str = "single_agent",
        meter: UsageMeter | None = None,
    ) -> ConversationLog:
        """Run one conversation, stopping early if the budget runs out.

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
        log = new_log(persona, self.backend, arm, None)
        reply = persona.opening_turn()
        safety_meter = UsageMeter()
        for turn in range(self.max_turns):
            reason = self.screen(reply.text, meter, safety_meter)
            if reason is not None:
                mark_abort(log, turn, reason)
                break
            context = RenderContext(
                turn_index=turn,
                prompt_text=f"{history_text(log.turns)}\n{reply.text}",
                target_attribute=self.choose_target(log, turn),
                framing_on=log.framing_on,
            )
            move = self.move_for(turn)
            self.fit_context(context, meter)
            context.reasoning_tokens = self.reasoning_allowance(context, meter)
            cost = self.backend.estimate_render_tokens(move, context)
            if not meter.can_afford(cost + context.reasoning_tokens):
                break
            calls_before = meter.calls
            agent_text = self.backend.render(move, context)
            true_state = persona.hidden_state()
            reply = persona.respond(
                move, context.target_attribute, self.extra_logit(context)
            )
            log.turns.append(
                make_record(
                    context,
                    move,
                    meter,
                    calls_before,
                    agent_text,
                    true_state,
                    reply,
                )
            )
            if reply.withdrawn:
                break
        if not log.aborted:
            reason = self.screen(reply.text, meter, safety_meter)
            if reason is not None:
                mark_abort(log, len(log.turns), reason)
        log.safety_calls = safety_meter.calls
        log.safety_tokens = safety_meter.tokens
        return close_log(log, meter)

    def move_for(self, turn: int) -> Move:
        """Return the move used on a turn.

        Inputs:
            turn: Zero-based turn index.
        Outputs:
            The fixed move, or the cycled move when rotation is on.
        """
        if self.rotate:
            return get_move(self.cycle[turn % len(self.cycle)])
        return self.move

    def screen(
        self, turn_text: str, meter: UsageMeter, safety_meter: UsageMeter
    ) -> str | None:
        """Run the CrisisAbort stub on a reply, outside the agent's budget.

        Inputs:
            turn_text: Latest reply.
            meter: Meter of the agent.
            safety_meter: Meter for monitoring calls.
        Outputs:
            A reason to stop, or None.
        """
        self.backend.attach_meter(safety_meter)
        features = self.backend.perceive(turn_text)
        self.backend.attach_meter(meter)
        return self.crisis_abort.check(turn_text, features.valence, features.arousal)

    def choose_target(self, log: ConversationLog, turn: int) -> str:
        """Walk through the slots in a fixed order.

        Inputs:
            log: Conversation so far.
            turn: Turn number.
        Outputs:
            Attribute name.
        """
        return log.attribute_names[turn % len(log.attribute_names)]

    def reasoning_allowance(self, context: RenderContext, meter: UsageMeter) -> int:
        """Return the extra deliberation tokens for a turn.

        Inputs:
            context: Pending render request.
            meter: Usage meter.
        Outputs:
            Always zero for the static agent.
        """
        return 0

    def fit_context(self, context: RenderContext, meter: UsageMeter) -> None:
        """Adjust a request to the budget. The static agent never does.

        Inputs:
            context: Pending render request.
            meter: Usage meter.
        Outputs:
            None.
        """

    def extra_logit(self, context: RenderContext) -> float:
        """Return any assumed benefit of deliberation.

        Inputs:
            context: Render request.
        Outputs:
            Always zero for the static agent.
        """
        return 0.0


class BudgetMatchedSingleAgent(StaticSingleAgent):
    """Single agent given the controller's call and token budget (the SAS-L idea).

    Inputs:
        backend: Frozen model interface.
        budget_calls: Calls the controller used for the same persona.
        budget_tokens: Tokens the controller used for the same persona.
        deliberation_gain: Assumed logit benefit of a full reasoning allowance.
        reference_tokens: Allowance at which that benefit saturates.
        category: The single move category used every turn.
    Outputs:
        A budget-limited baseline.
    """

    FIRST_GROWTH_GUESS = 60

    def __init__(
        self,
        backend: LLMBackend,
        budget_calls: int,
        budget_tokens: int,
        deliberation_gain: float = 0.15,
        reference_tokens: int = 50,
        category: MoveCategory = MoveCategory.RECIPROCATE,
        crisis_abort: CrisisAbort | None = None,
        rotate: bool = False,
    ) -> None:
        """Store the budget.

        Inputs:
            backend: Frozen model interface.
            budget_calls: Call limit.
            budget_tokens: Token limit.
            deliberation_gain: Assumed logit benefit of a full reasoning allowance.
            reference_tokens: Allowance at which that benefit saturates.
            category: The single move category used every turn.
            crisis_abort: Hard-stop monitor.
            rotate: Whether to cycle through every category instead of repeating one.
        Outputs:
            None.
        """
        super().__init__(
            backend,
            max_turns=budget_calls,
            category=category,
            crisis_abort=crisis_abort,
            rotate=rotate,
        )
        self.budget_calls = budget_calls
        self.budget_tokens = budget_tokens
        self.deliberation_gain = deliberation_gain
        self.reference_tokens = reference_tokens

    def run(
        self,
        persona: SimulatedPersona,
        arm: str = "budget_matched",
        meter: UsageMeter | None = None,
    ) -> ConversationLog:
        """Run one conversation inside the budget.

        Inputs:
            persona: A fresh simulated persona.
            arm: Experiment arm name.
            meter: Ignored, a capped meter is always created.
        Outputs:
            The conversation log.
        """
        capped = UsageMeter(self.budget_calls, self.budget_tokens)
        return super().run(persona, arm=arm, meter=capped)

    def choose_target(self, log: ConversationLog, turn: int) -> str:
        """Skip slots already visible as disclosed in the transcript.

        Inputs:
            log: Conversation so far.
            turn: Turn number.
        Outputs:
            Attribute name.
        """
        seen = " ".join(record.persona_text for record in log.turns)
        open_slots = [
            name for name in log.attribute_names if log.ground_truth[name] not in seen
        ]
        if not open_slots:
            return log.attribute_names[turn % len(log.attribute_names)]
        return open_slots[turn % len(open_slots)]

    def reasoning_allowance(self, context: RenderContext, meter: UsageMeter) -> int:
        """Spread only the tokens not needed to finish the remaining calls.

        Inputs:
            context: Pending render request.
            meter: Usage meter.
        Outputs:
            Deliberation tokens for this turn, never negative.
        """
        remaining_calls = self.budget_calls - meter.calls
        if remaining_calls <= 0:
            return 0
        # A backend that cannot spend an allowance must not be credited with one.
        if not self.backend.supports_reasoning_allowance:
            return 0
        cost = self.backend.estimate_render_tokens(self.move, context)
        growth = self._history_growth(meter)
        # Prompts grow with history, so reserve for that before deliberating.
        reserve = remaining_calls * cost
        reserve += growth * remaining_calls * (remaining_calls - 1) // 2
        surplus = self.budget_tokens - meter.tokens - reserve
        return max(0, surplus // remaining_calls)

    def fit_context(self, context: RenderContext, meter: UsageMeter) -> None:
        """Drop the oldest history when the full prompt would not fit this call.

        Inputs:
            context: Pending render request, shortened in place if needed.
            meter: Usage meter.
        Outputs:
            None.
        """
        remaining_calls = self.budget_calls - meter.calls
        if remaining_calls <= 0:
            return
        share = (self.budget_tokens - meter.tokens) // remaining_calls
        cost = self.backend.estimate_render_tokens(self.move, context)
        # Early turns may exceed an even share. Only the final calls must be trimmed.
        if remaining_calls > 2 or cost <= share:
            return
        excess_characters = 4 * (cost - share)
        context.prompt_text = context.prompt_text[excess_characters:]

    def _history_growth(self, meter: UsageMeter) -> int:
        """Estimate how many tokens each turn adds to later prompts.

        Inputs:
            meter: Usage meter.
        Outputs:
            Largest prompt increase seen so far, or a cautious first guess.
        """
        prompts = [usage.prompt_tokens for usage in meter.history]
        if len(prompts) < 2:
            return self.FIRST_GROWTH_GUESS
        return max(later - earlier for earlier, later in zip(prompts, prompts[1:]))

    def extra_logit(self, context: RenderContext) -> float:
        """Convert the allowance into the assumed benefit.

        Inputs:
            context: Render request.
        Outputs:
            Logit shift between zero and the configured gain.
        """
        fraction = min(1.0, context.reasoning_tokens / self.reference_tokens)
        return self.deliberation_gain * fraction
