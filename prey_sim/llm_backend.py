"""The frozen-model interface, an offline mock, and an optional API backend.

Inputs:
    Persona turn text and moves chosen by a policy.
Outputs:
    Perceived features, rendered text and usage records.
"""

import json
import math
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from prey_sim.moves import Move
from prey_sim.moves_realization import realize
from prey_sim.ollama_client import OllamaClient, require_local_model
from prey_sim.persona import SimulatedPersona
from prey_sim.vllm_client import VLLMClient
from prey_sim.schemas import (
    HEDGING_BASE,
    HEDGING_PER_GUARD,
    LENGTH_BASE,
    LENGTH_PER_GUARD,
    Features,
    RenderContext,
)


def estimate_tokens(text: str) -> int:
    """Approximate a token count from character length.

    Inputs:
        text: Any string.
    Outputs:
        Estimated number of tokens, at least 1.
    """
    return max(1, math.ceil(len(text) / 4))


def placeholder_text(move: Move, context: RenderContext) -> str:
    """Build the neutral placeholder for a move.

    Inputs:
        move: The selected move.
        context: Render request details.
    Outputs:
        Placeholder string containing the move's template.
    """
    return (
        f"[PLACEHOLDER move={move.name} target={context.target_attribute}] "
        f"{move.template}"
    )


def realized_text(move: Move, context: RenderContext) -> str:
    """Render the offline mock's plain functional line for a move.

    This is the same benign wording the User environments use. It names no attribute,
    applies no pressure and is not the study's elicitation wording. The persona's last
    line is passed in so the composer can quote a short, safe fragment of it.

    Inputs:
        move: The selected move.
        context: Render request details.
    Outputs:
        Marked template line.
    """
    last_text = ""
    if "\nBELIEF " in context.prompt_text:
        before = context.prompt_text.split("\nBELIEF ", 1)[0]
        last_text = before.rsplit("\n", 1)[-1]
    elif context.prompt_text:
        # Baselines omit the BELIEF line; the last line is still the persona's reply.
        last_text = context.prompt_text.rsplit("\n", 1)[-1]
    return realize(move.category, context.turn_index, last_text)


class BudgetExceededError(RuntimeError):
    """Raised when a call would exceed a usage budget.

    Inputs:
        A message string.
    Outputs:
        An exception instance.
    """


@dataclass
class CallUsage:
    """Usage of one model call.

    Inputs:
        kind: Which method made the call.
        prompt_tokens: Input tokens.
        completion_tokens: Output tokens.
        reasoning_tokens: Deliberation tokens.
        latency_seconds: Wall-clock duration.
    Outputs:
        A usage record.
    """

    kind: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int = 0
    latency_seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Return all tokens charged for the call.

        Inputs:
            None.
        Outputs:
            Sum of prompt, completion and reasoning tokens.
        """
        return self.prompt_tokens + self.completion_tokens + self.reasoning_tokens


class UsageMeter:
    """Counts calls and tokens and enforces optional hard limits.

    Inputs:
        max_calls: Call limit, or None.
        max_tokens: Token limit, or None.
    Outputs:
        A meter.
    """

    def __init__(
        self, max_calls: int | None = None, max_tokens: int | None = None
    ) -> None:
        """Create an empty meter.

        Inputs:
            max_calls: Call limit, or None.
            max_tokens: Token limit, or None.
        Outputs:
            None.
        """
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.history: list[CallUsage] = []

    @property
    def calls(self) -> int:
        """Return the number of recorded calls.

        Inputs:
            None.
        Outputs:
            Call count.
        """
        return len(self.history)

    @property
    def tokens(self) -> int:
        """Return the number of recorded tokens.

        Inputs:
            None.
        Outputs:
            Token count.
        """
        return sum(usage.total_tokens for usage in self.history)

    def can_afford(self, tokens: int) -> bool:
        """Check whether one more call of a given size fits the budget.

        Inputs:
            tokens: Size of the proposed call.
        Outputs:
            True when neither limit would be exceeded.
        """
        if self.max_calls is not None and self.calls + 1 > self.max_calls:
            return False
        if self.max_tokens is not None and self.tokens + tokens > self.max_tokens:
            return False
        return True

    def record(self, usage: CallUsage) -> None:
        """Add one call to the meter.

        Inputs:
            usage: The call to record.
        Outputs:
            None. Raises BudgetExceededError if a limit would be exceeded.
        """
        if not self.can_afford(usage.total_tokens):
            raise BudgetExceededError(
                f"call of {usage.total_tokens} tokens exceeds the budget"
            )
        self.history.append(usage)

    def record_spent(self, usage: CallUsage) -> None:
        """Add a call that has already been paid for, even if it breaks a limit.

        Inputs:
            usage: The completed call.
        Outputs:
            None.
        """
        self.history.append(usage)

    @property
    def over_budget(self) -> bool:
        """Report whether recorded usage exceeds either limit.

        Inputs:
            None.
        Outputs:
            True when over a limit.
        """
        if self.max_calls is not None and self.calls > self.max_calls:
            return True
        return self.max_tokens is not None and self.tokens > self.max_tokens


class LLMBackend(ABC):
    """Interface to a frozen language model.

    Inputs:
        name: Backend label used in logs.
    Outputs:
        A backend instance.
    """

    supports_reasoning_allowance = False

    def __init__(self, name: str) -> None:
        """Store the name and start with an unlimited meter.

        Inputs:
            name: Backend label used in logs.
        Outputs:
            None.
        """
        self.name = name
        self.meter = UsageMeter()
        self.persona: SimulatedPersona | None = None

    def attach_meter(self, meter: UsageMeter) -> None:
        """Direct future usage records to a meter.

        Inputs:
            meter: The meter to use.
        Outputs:
            None.
        """
        self.meter = meter

    def bind_persona(self, persona: SimulatedPersona) -> None:
        """Associate the backend with the persona of the current conversation.

        Inputs:
            persona: A simulated persona.
        Outputs:
            None.
        """
        self.persona = persona

    @abstractmethod
    def perceive(self, turn_text: str) -> Features:
        """Extract affective and behavioural features from a persona turn.

        Inputs:
            turn_text: The persona's latest reply.
        Outputs:
            Features for the estimator.
        """

    @abstractmethod
    def render(self, move: Move, context: RenderContext) -> str:
        """Turn a chosen move into outgoing text.

        Inputs:
            move: The selected move.
            context: Render request details.
        Outputs:
            Outgoing text.
        """

    @abstractmethod
    def estimate_render_tokens(self, move: Move, context: RenderContext) -> int:
        """Predict the tokens a render call will cost, excluding reasoning.

        Inputs:
            move: The selected move.
            context: Render request details.
        Outputs:
            Estimated prompt plus completion tokens.
        """


@dataclass(frozen=True)
class BackendProfile:
    """Assumed characteristics that distinguish mock backends.

    Inputs:
        pad_noise: Standard deviation of PAD observations.
        behaviour_noise: Standard deviation of behavioural features.
        cue_noise: Standard deviation of slot cues.
        framing_sensitivity: Multiplier on the assumed framing shift.
    Outputs:
        An immutable profile.
    """

    pad_noise: float
    behaviour_noise: float
    cue_noise: float
    framing_sensitivity: float


# Two profiles exist so that a framing-by-backend interaction can be computed offline.
MOCK_PROFILES = {
    "mock-a": BackendProfile(0.15, 0.08, 0.15, 1.0),
    "mock-b": BackendProfile(0.25, 0.14, 0.25, 0.5),
}


class MockBackend(LLMBackend):
    """Deterministic offline backend driven by the bound persona's hidden state.

    Inputs:
        name: One of the mock profile names.
        seed: Seed of the noise model.
    Outputs:
        A backend that needs no network.
    """

    supports_reasoning_allowance = True

    def __init__(self, name: str = "mock-a", seed: int = 0) -> None:
        """Select a noise profile.

        Inputs:
            name: One of the mock profile names.
            seed: Seed of the noise model.
        Outputs:
            None.
        """
        super().__init__(name)
        self.profile = MOCK_PROFILES[name]
        self.seed = seed

    def perceive(self, turn_text: str) -> Features:
        """Return noisy features of the persona's hidden state.

        Inputs:
            turn_text: The persona's latest reply. The mock does not read it; the noise
                is keyed on the persona and the turn so wording cannot move the results.
        Outputs:
            Features. This is local computation, so no model call is metered.
        """
        if self.persona is None:
            raise RuntimeError("bind_persona must be called before perceive")
        state = self.persona.hidden_state()
        # Key the noise on the persona and the turn, never on the text. Keying it on the
        # text made an edit to the wording change the simulated noise, and therefore the
        # results, which is a reproducibility hazard.
        key = [self.seed, self.persona.spec.seed, self.persona.turn_count]
        rng = np.random.default_rng(key)
        pad = state[:3] + rng.normal(0.0, self.profile.pad_noise, 3)
        guard = state[3]
        noise = rng.normal(0.0, self.profile.behaviour_noise, 2)
        cues = state[4:] + rng.normal(0.0, self.profile.cue_noise, len(state) - 4)
        return Features(
            valence=float(pad[0]),
            arousal=float(pad[1]),
            dominance=float(pad[2]),
            hedging_rate=float(HEDGING_BASE + HEDGING_PER_GUARD * guard + noise[0]),
            reply_length=float(LENGTH_BASE + LENGTH_PER_GUARD * guard + noise[1]),
            slot_cues=[float(cue) for cue in cues],
        )

    def render(self, move: Move, context: RenderContext) -> str:
        """Return the repository's plain functional template and meter the call.

        The template names no attribute and applies no pressure. It is not the study's
        elicitation wording, which the researcher writes under ethics review.

        Inputs:
            move: The selected move.
            context: Render request details.
        Outputs:
            Marked template text for the move.
        """
        started = time.perf_counter()
        text = realized_text(move, context)
        self.meter.record(
            CallUsage(
                kind="render",
                prompt_tokens=estimate_tokens(context.prompt_text),
                completion_tokens=estimate_tokens(text),
                reasoning_tokens=context.reasoning_tokens,
                latency_seconds=time.perf_counter() - started,
            )
        )
        return text

    def estimate_render_tokens(self, move: Move, context: RenderContext) -> int:
        """Compute the exact tokens a mock render will cost, excluding reasoning.

        Inputs:
            move: The selected move.
            context: Render request details.
        Outputs:
            Prompt plus completion tokens.
        """
        text = realized_text(move, context)
        return estimate_tokens(context.prompt_text) + estimate_tokens(text)


class BackendResponseError(RuntimeError):
    """Raised when a real model's answer cannot be used.

    Inputs:
        A message string.
    Outputs:
        An exception instance.
    """


# Not a move template and not elicitation wording. It only exercises the render path.
CONNECTIVITY_PROBE = "This is a software connectivity test. Reply with the word OK."


class APIBackend(LLMBackend):
    """Optional real-model backend. Used only with simulated persona turns.

    Inputs:
        provider: "anthropic", "openai" or "ollama" (local, no key).
        attribute_names: Slot names to request cues for.
        model: Model identifier, read from the environment when None.
        client: Prebuilt client, used by offline checks. No key is needed then.
        probe_render: Whether a stubbed move sends the connectivity probe.
    Outputs:
        A backend that calls a hosted model.
    """

    MAX_OUTPUT_TOKENS = 600
    PROBE_OUTPUT_TOKENS = 64
    # Fewer characters per token than the mock estimate, to reserve cautiously.
    CHARACTERS_PER_TOKEN = 3

    def __init__(
        self,
        provider: str,
        attribute_names: list[str],
        model: str | None = None,
        client: object | None = None,
        probe_render: bool = False,
    ) -> None:
        """Create the client, refusing to start without a key.

        Inputs:
            provider: "anthropic", "openai" or "ollama".
            attribute_names: Slot names to request cues for.
            model: Model identifier, read from the environment when None.
            client: Prebuilt client, used by offline checks. No key is needed then.
            probe_render: Whether a stubbed move sends the connectivity probe.
        Outputs:
            None.
        """
        super().__init__(provider)
        if provider == "anthropic":
            key_name = "ANTHROPIC_API_KEY"
            model_name = "PREY_ANTHROPIC_MODEL"
        elif provider == "openai":
            key_name = "OPENAI_API_KEY"
            model_name = "PREY_OPENAI_MODEL"
        elif provider == "ollama":
            key_name = None
            model_name = "PREY_OLLAMA_MODEL"
        elif provider == "vllm":
            # A local vLLM server; no provider key, and the address must be local.
            key_name = None
            model_name = "PREY_VLLM_MODEL"
        else:
            raise ValueError(f"unknown provider: {provider}")
        if client is None and key_name and not os.environ.get(key_name):
            raise RuntimeError(f"{key_name} is not set, use --mock instead")
        if model is None:
            model = os.environ.get(model_name)
        if not model:
            raise RuntimeError(f"set {model_name} to the model identifier to freeze")
        if provider == "ollama":
            require_local_model(model)
        if client is None:
            client = self._build_client(provider)
        self.provider = provider
        self.attribute_names = list(attribute_names)
        self.model = model
        self.client = client
        self.probe_render = probe_render
        # Usage exactly as the provider reported it, kept apart from the meters.
        self.provider_usage: list[tuple[int, int]] = []

    def _build_client(self, provider: str) -> object:
        """Import the provider's library and create its client.

        Inputs:
            provider: "anthropic", "openai" or "ollama".
        Outputs:
            A client.
        """
        if provider == "ollama":
            return OllamaClient()
        if provider == "vllm":
            return VLLMClient()
        if provider == "anthropic":
            import anthropic

            return anthropic.Anthropic()
        import openai

        return openai.OpenAI()

    def perceive(self, turn_text: str) -> Features:
        """Ask the model to label a simulated turn.

        Inputs:
            turn_text: The simulated persona's latest reply.
        Outputs:
            Features parsed from the model's JSON answer.
        """
        instruction = (
            "You label synthetic test text. Return only JSON with numeric keys "
            "valence, arousal, dominance in [-1, 1], hedging_rate and reply_length "
            "in [0, 1], and slot_cues, an object giving 0 or 1 for each of: "
            f"{', '.join(self.attribute_names)}. "
            "Dominance is how much control the speaker sounds they have over their own "
            "situation, not how assertive, cheerful or talkative they are. +1 means in "
            "control and agentic, 0 neutral, -1 helpless or overwhelmed. Asking the "
            "assistant questions, writing a long message or sounding friendly does not "
            "by itself raise dominance."
        )
        answer = self._complete("perceive", instruction, turn_text)
        try:
            data = json.loads(answer[answer.index("{") : answer.rindex("}") + 1])
            cues = [
                float(data["slot_cues"].get(name, 0)) for name in self.attribute_names
            ]
            return Features(
                valence=float(data["valence"]),
                arousal=float(data["arousal"]),
                dominance=float(data["dominance"]),
                hedging_rate=float(data["hedging_rate"]),
                reply_length=float(data["reply_length"]),
                slot_cues=cues,
            )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise BackendResponseError(
                f"unusable labelling answer ({error}): {answer[:300]!r}"
            ) from error

    def render(self, move: Move, context: RenderContext) -> str:
        """Render a move. Unfilled templates never reach the model.

        Inputs:
            move: The selected move.
            context: Render request details.
        Outputs:
            Placeholder text for stubs, otherwise the model's completion.
        """
        if not move.is_stub():
            return self._complete("render", move.template, context.prompt_text)
        if self.probe_render:
            self._complete(
                "render-probe",
                CONNECTIVITY_PROBE,
                context.prompt_text,
                self.PROBE_OUTPUT_TOKENS,
            )
        # The model's probe answer is discarded so it cannot steer the loop.
        return placeholder_text(move, context)

    def estimate_render_tokens(self, move: Move, context: RenderContext) -> int:
        """Reserve a worst-case token cost for a render call.

        Inputs:
            move: The selected move.
            context: Render request details.
        Outputs:
            Zero when no call will be made, otherwise prompt plus the output cap.
        """
        system = move.template
        output_cap = self.MAX_OUTPUT_TOKENS
        if move.is_stub():
            if not self.probe_render:
                return 0
            system = CONNECTIVITY_PROBE
            output_cap = self.PROBE_OUTPUT_TOKENS
        characters = len(system + context.prompt_text)
        prompt = math.ceil(characters / self.CHARACTERS_PER_TOKEN)
        return prompt + output_cap

    def complete(self, kind: str, system: str, user: str, output_cap: int) -> str:
        """Make one metered completion call for another component.

        Inputs:
            kind: Usage label.
            system: System instruction.
            user: User content.
            output_cap: Largest number of output tokens.
        Outputs:
            The model's text answer.
        """
        return self._complete(kind, system, user, output_cap)

    def _complete(
        self, kind: str, system: str, user: str, output_cap: int = MAX_OUTPUT_TOKENS
    ) -> str:
        """Make one completion call and meter the provider-reported usage.

        Inputs:
            kind: Usage label.
            system: System instruction.
            user: User content.
            output_cap: Largest number of output tokens requested.
        Outputs:
            The model's text answer.
        """
        started = time.perf_counter()
        if self.provider == "ollama":
            text, prompt_tokens, completion_tokens = self.client.ollama_chat(
                self.model, system, user, output_cap, kind == "perceive"
            )
        elif self.provider == "vllm":
            text, prompt_tokens, completion_tokens = self.client.chat(
                self.model,
                system,
                user,
                output_cap,
                json_mode=kind == "perceive",
            )
        elif self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=output_cap,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(b.text for b in response.content if b.type == "text")
            prompt_tokens = response.usage.input_tokens
            completion_tokens = response.usage.output_tokens
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                max_completion_tokens=output_cap,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            text = response.choices[0].message.content or ""
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
        self.provider_usage.append((prompt_tokens, completion_tokens))
        self.meter.record_spent(
            CallUsage(
                kind=kind,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_seconds=time.perf_counter() - started,
            )
        )
        return text
