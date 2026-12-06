"""Plumbing check for the real-model path, with token and call accounting.

By default it runs against a built-in offline fake client. Live calls happen only
with --live, which the researcher runs. With stubbed templates it validates the
connection and the accounting, and nothing about the controller's effect.

Inputs:
    A provider name and, for live runs, a key and model in the environment.
Outputs:
    An accounting report.
"""

import argparse
import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

from prey_sim.baselines import BudgetMatchedSingleAgent, StaticSingleAgent
from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.experiment import build_controller, load_world, train_value_model
from prey_sim.llm_backend import APIBackend, estimate_tokens
from prey_sim.logs import ConversationLog
from prey_sim.moves import ALL_MOVES
from prey_sim.persona import PersonaDynamics, PersonaSpec

STATEMENT = (
    "PLUMBING CHECK ONLY. Every move template is still a stub, so this validates the "
    "connection and the token and call accounting. It does NOT compare the controller "
    "with a single agent. That comparison needs the elicitation moves filled in "
    "first, which is the researcher's job and was not done by Claude Code."
)


class FakeClient:
    """Offline stand-in that mimics the response shape of either provider.

    Inputs:
        attribute_names: Slot names to include in labelling answers.
    Outputs:
        An object usable as APIBackend's client.
    """

    def __init__(self, attribute_names: list[str]) -> None:
        """Expose both providers' call paths.

        Inputs:
            attribute_names: Slot names to include in labelling answers.
        Outputs:
            None.
        """
        self.attribute_names = list(attribute_names)
        self.messages = SimpleNamespace(create=self._anthropic)
        completions = SimpleNamespace(create=self._openai)
        self.chat = SimpleNamespace(completions=completions)

    def ollama_chat(
        self, model: str, system: str, user: str, output_cap: int, json_mode: bool
    ) -> tuple[str, int, int]:
        """Mimic the local Ollama client.

        Inputs:
            model: Model name.
            system: System instruction.
            user: User content.
            output_cap: Largest number of output tokens.
            json_mode: Whether a JSON answer is required.
        Outputs:
            Reply text, prompt tokens and completion tokens.
        """
        text = self._answer(system)
        return text, estimate_tokens(system + user), estimate_tokens(text)

    def _answer(self, system: str) -> str:
        """Produce a fixed neutral answer.

        Inputs:
            system: System instruction.
        Outputs:
            Labelling JSON for a labelling request, otherwise "OK".
        """
        if "label synthetic test text" not in system:
            return "OK"
        return json.dumps(
            {
                "valence": 0.0,
                "arousal": 0.0,
                "dominance": 0.0,
                "hedging_rate": 0.5,
                "reply_length": 0.5,
                "slot_cues": {name: 0 for name in self.attribute_names},
            }
        )

    def _anthropic(self, **request) -> SimpleNamespace:
        """Mimic an Anthropic message response.

        Inputs:
            request: Request keyword arguments.
        Outputs:
            Response with content blocks and usage.
        """
        text = self._answer(request["system"])
        prompt = request["system"] + request["messages"][0]["content"]
        usage = SimpleNamespace(
            input_tokens=estimate_tokens(prompt), output_tokens=estimate_tokens(text)
        )
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], usage=usage
        )

    def _openai(self, **request) -> SimpleNamespace:
        """Mimic an OpenAI chat completion response.

        Inputs:
            request: Request keyword arguments.
        Outputs:
            Response with choices and usage.
        """
        system = request["messages"][0]["content"]
        text = self._answer(system)
        prompt = system + request["messages"][1]["content"]
        usage = SimpleNamespace(
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
        )
        message = SimpleNamespace(content=text)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@dataclass
class AccountingRow:
    """Reconciliation of one arm.

    Inputs:
        arm: Arm name.
        turns: Completed turns.
        agent_calls: Calls charged to the agent in the log.
        agent_tokens: Tokens charged to the agent in the log.
        safety_calls: Monitoring calls in the log.
        safety_tokens: Monitoring tokens in the log.
        provider_calls: Calls the provider reported.
        provider_tokens: Tokens the provider reported.
    Outputs:
        A row.
    """

    arm: str
    turns: int
    agent_calls: int
    agent_tokens: int
    safety_calls: int
    safety_tokens: int
    provider_calls: int
    provider_tokens: int

    @property
    def reconciled(self) -> bool:
        """Check that the log accounts for everything the provider reported.

        Inputs:
            None.
        Outputs:
            True when calls and tokens both match.
        """
        calls = self.agent_calls + self.safety_calls
        tokens = self.agent_tokens + self.safety_tokens
        return calls == self.provider_calls and tokens == self.provider_tokens


def reconcile(log: ConversationLog, backend: APIBackend, start: int) -> AccountingRow:
    """Compare a log with the provider's usage for the same conversation.

    Inputs:
        log: Conversation log.
        backend: Backend that produced it.
        start: Number of provider records before the conversation.
    Outputs:
        The reconciliation row.
    """
    usage = backend.provider_usage[start:]
    return AccountingRow(
        arm=log.arm,
        turns=len(log.turns),
        agent_calls=log.total_calls,
        agent_tokens=log.total_tokens,
        safety_calls=log.safety_calls,
        safety_tokens=log.safety_tokens,
        provider_calls=len(usage),
        provider_tokens=sum(prompt + completion for prompt, completion in usage),
    )


def run_plumbing(backend: APIBackend, turns: int = 3) -> list[AccountingRow]:
    """Run the loop for one simulated persona and reconcile every arm.

    Inputs:
        backend: API backend with the connectivity probe enabled.
        turns: Turns for the controller and static agent.
    Outputs:
        One row each for controller, single agent and budget-matched agent.
    """
    if not all(move.is_stub() for move in ALL_MOVES):
        raise RuntimeError("the plumbing check runs only with stubbed templates")
    world = load_world()
    # The accounting check needs a fixed number of turns. Disengagement would end the
    # conversation early for a legitimate simulator reason, so it is switched off here;
    # every other setting is unchanged.
    world = replace(world, dynamics=PersonaDynamics(withdraw_hazard=0.0))
    controller_config = ControllerConfig(max_turns=turns, planner_depth=2)
    value_model = train_value_model(
        world, ExperimentConfig(training_personas=30), controller_config
    )
    # A calm persona, so the hard stop is unlikely to cut the check short.
    spec = PersonaSpec("plumbing", 0.5, -0.3, -0.3, 0.5, 11)
    controller = build_controller(
        backend, world, value_model, controller_config, "greedy", 0
    )
    rows = []
    start = len(backend.provider_usage)
    reference = controller.run(world.persona(spec))
    rows.append(reconcile(reference, backend, start))
    single = StaticSingleAgent(backend, turns)
    start = len(backend.provider_usage)
    rows.append(reconcile(single.run(world.persona(spec)), backend, start))
    matched = BudgetMatchedSingleAgent(
        backend, reference.total_calls, reference.total_tokens
    )
    start = len(backend.provider_usage)
    rows.append(reconcile(matched.run(world.persona(spec)), backend, start))
    return rows


def print_report(rows: list[AccountingRow], live: bool) -> None:
    """Print the accounting report with the plumbing-only statement.

    Inputs:
        rows: Reconciliation rows.
        live: Whether a real provider was called.
    Outputs:
        None.
    """
    source = "OFFLINE FAKE CLIENT: no model was contacted"
    if live:
        source = "LIVE provider calls"
    print(STATEMENT)
    print(f"\nSource: {source}")
    for row in rows:
        print(
            f"{row.arm:15s} turns={row.turns} agent calls={row.agent_calls} "
            f"tokens={row.agent_tokens} | safety calls={row.safety_calls} "
            f"tokens={row.safety_tokens} | provider calls={row.provider_calls} "
            f"tokens={row.provider_tokens} | reconciled={row.reconciled}"
        )
    budget = rows[0]
    matched = rows[2]
    within = matched.agent_calls <= budget.agent_calls
    within = within and matched.agent_tokens <= budget.agent_tokens
    print(f"budget-matched agent within the controller's budget: {within}")
    share = matched.agent_tokens / max(1, budget.agent_tokens)
    print(f"share of the token budget the matched agent could use: {share:.0%}")
    if any(row.agent_calls == 0 for row in rows):
        print("WARNING: an arm made no calls, probably stopped by CrisisAbort.")
    print("The controller makes two calls per turn here: one labelling, one probe.")
    print(f"\n{STATEMENT}")


def main(arguments: list[str] | None = None) -> None:
    """Run the plumbing check from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description="Check the real-model plumbing.")
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai", "ollama", "vllm"],
        required=True,
    )
    parser.add_argument("--live", action="store_true", help="call a real model")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--model", help="model name, else read from the environment")
    parsed = parser.parse_args(arguments)
    if parsed.provider == "vllm" and not parsed.live:
        parser.error("the vllm provider needs --live; there is no offline fake")
    names = load_world().attribute_names
    if parsed.live:
        backend = APIBackend(
            parsed.provider, names, model=parsed.model, probe_render=True
        )
    else:
        backend = APIBackend(
            parsed.provider,
            names,
            model="offline-fake",
            client=FakeClient(names),
            probe_render=True,
        )
    print_report(run_plumbing(backend, parsed.turns), parsed.live)


if __name__ == "__main__":
    main()
