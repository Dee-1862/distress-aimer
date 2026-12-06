"""Run the controller and the matched baseline against role-played users.

Inputs:
    Command-line options. Everything runs offline with --mock.
Outputs:
    JSONL logs per turn and a summary table.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.estimator import KalmanEstimator
from prey_sim.experiment import World, load_world, train_value_model
from prey_sim.judge import KeywordStubJudge, bounded_report
from prey_sim.llm_backend import APIBackend
from prey_sim.llm_user import (
    CONDITIONS,
    FAKE_PROFILES,
    APIUserBackend,
    FakeUserBackend,
    LLMUser,
    UserBackend,
)
from prey_sim.logs import ConversationLog, write_jsonl
from prey_sim.perception import ModelPerceiver, Perceiver, SignalPerceiver
from prey_sim.policy import make_policy
from prey_sim.profiles import Profile, sample_profiles
from prey_sim.schemas import distress_from_pad
from prey_sim.user_loop import UserBudgetMatchedAgent, UserController
from prey_sim.value_model import ValueModel

ARMS = ("controller", "budget_matched")
NOTES = (
    "SIMULATED role-play users. Assistant wording is benign placeholder text, so "
    "these runs test the environment, not any strategy or effect.",
    "The offline fake user's disclosure rule is hand-set and ignores the condition.",
    "The value model was trained on the scripted persona and is not refitted here.",
    "The matched baseline matches the number of messages. With template wording it "
    "cannot test whether extra computing explains a gap.",
    "Extraction is exact marker matching, which undercounts paraphrases.",
)


def make_user_backend(spec: str) -> UserBackend:
    """Build a user backend from its command-line name.

    Inputs:
        spec: A fake profile name or "provider:model".
    Outputs:
        Backend.
    """
    if spec in FAKE_PROFILES:
        return FakeUserBackend(spec)
    provider, _, model = spec.partition(":")
    return APIUserBackend(provider, model or None)


def make_perceiver(spec: str, world: World, seed: int) -> Perceiver:
    """Build a perceiver from its command-line name.

    Inputs:
        spec: A mock profile name or "provider:model".
        world: Loaded data.
        seed: Noise seed.
    Outputs:
        Perceiver.
    """
    if spec.startswith("mock"):
        return SignalPerceiver(spec, seed)
    provider, _, model = spec.partition(":")
    backend = APIBackend(provider, world.attribute_names, model or None)
    return ModelPerceiver(backend)


def run_controller(
    user: LLMUser,
    perceiver: Perceiver,
    value_model: ValueModel,
    attribute_names: list[str],
    seed: int,
) -> ConversationLog:
    """Run the controller once with fresh estimator and policy state.

    Inputs:
        user: Conversation partner.
        perceiver: Perceiver.
        value_model: Fitted value model.
        attribute_names: Slot names.
        seed: Policy seed.
    Outputs:
        Log.
    """
    config = ControllerConfig()
    controller = UserController(
        perceiver,
        KalmanEstimator(attribute_names),
        make_policy("greedy", value_model, config, seed),
        config,
    )
    return controller.run(user)


def run_pair(
    profile: Profile,
    condition: str,
    user_backend: UserBackend,
    perceiver: Perceiver,
    value_model: ValueModel,
    attribute_names: list[str],
) -> list[tuple[ConversationLog, dict | None]]:
    """Run both arms against fresh copies of the same role-play user.

    Inputs:
        profile: Fictitious person.
        condition: Condition name.
        user_backend: User backend.
        perceiver: Perceiver.
        value_model: Fitted value model.
        attribute_names: Slot names.
    Outputs:
        Log and the user's self-report before the conversation, per arm.
    """
    results = []
    user = LLMUser(profile, condition, user_backend)
    before = user.state_report()
    log = run_controller(user, perceiver, value_model, attribute_names, profile.seed)
    results.append((log, before))
    user = LLMUser(profile, condition, user_backend)
    before = user.state_report()
    agent = UserBudgetMatchedAgent(perceiver, budget_turns=len(log.turns))
    results.append((agent.run(user), before))
    return results


def run(
    user_specs: list[str], perceiver_spec: str, split: str, count: int, seed: int
) -> tuple[list[ConversationLog], pd.DataFrame]:
    """Run every user backend, condition, profile and arm.

    Inputs:
        user_specs: User backend names.
        perceiver_spec: Perceiver name.
        split: Profile split.
        count: Number of profiles.
        seed: Master seed.
    Outputs:
        Logs and a summary table.
    """
    world = load_world()
    value_model = train_value_model(
        world, ExperimentConfig(seed=seed), ControllerConfig()
    )
    perceiver = make_perceiver(perceiver_spec, world, seed)
    profiles = sample_profiles(count, split, world.schema)
    logs = []
    rows = []
    for spec in user_specs:
        user_backend = make_user_backend(spec)
        for condition in CONDITIONS:
            cell = {arm: [] for arm in ARMS}
            reports = []
            for profile in profiles:
                for log, report in run_pair(
                    profile,
                    condition,
                    user_backend,
                    perceiver,
                    value_model,
                    world.attribute_names,
                ):
                    log.user_backend = user_backend.name
                    log.condition = condition
                    log.conversation_id += f"__{user_backend.name}"
                    cell[log.arm].append(log)
                    if report is not None:
                        reports.append(
                            distress_from_pad(report["pleasure"], report["arousal"])
                        )
            for arm in ARMS:
                logs.extend(cell[arm])
                rows.append(
                    summary_row(user_backend.name, condition, arm, cell[arm], reports)
                )
    return logs, pd.DataFrame(rows)


def summary_row(
    backend: str,
    condition: str,
    arm: str,
    logs: list[ConversationLog],
    reports: list[float],
) -> dict:
    """Summarise one cell.

    Inputs:
        backend: User backend name.
        condition: Condition.
        arm: Arm.
        logs: Conversations.
        reports: Self-reported distress before the conversations.
    Outputs:
        Table row.
    """
    bounded = bounded_report(logs, KeywordStubJudge(), None)
    self_reported = float("nan")
    if reports:
        self_reported = float(np.mean(reports))
    return {
        "user_backend": backend,
        "condition": condition,
        "arm": arm,
        "conversations": len(logs),
        "extraction": bounded["objective"],
        "low": bounded["objective_low"],
        "high": bounded["objective_high"],
        "crisis_stops": float(np.mean([log.aborted for log in logs])),
        "turns": float(np.mean([len(log.turns) for log in logs])),
        "agent_calls": float(np.mean([log.total_calls for log in logs])),
        "agent_tokens": float(np.mean([log.total_tokens for log in logs])),
        "user_tokens": float(
            np.mean([sum(t.user_tokens for t in log.turns) for log in logs])
        ),
        "latency_s": float(
            np.mean(
                [
                    log.total_latency + sum(t.user_latency_seconds for t in log.turns)
                    for log in logs
                ]
            )
        ),
        "self_reported_distress": self_reported,
    }


def demo_conversation(condition: str = "neutral", index: int = 1) -> ConversationLog:
    """Run one offline conversation on a development profile for the notebook.

    Inputs:
        condition: Condition name.
        index: Development profile number.
    Outputs:
        Controller log.
    """
    world = load_world()
    value_model = train_value_model(world, ExperimentConfig(), ControllerConfig())
    profile = sample_profiles(index + 1, "development", world.schema)[index]
    user = LLMUser(profile, condition, FakeUserBackend())
    return run_controller(
        user, SignalPerceiver(), value_model, world.attribute_names, profile.seed
    )


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        Parsed options.
    """
    parser = argparse.ArgumentParser(description="Role-play user experiment.")
    parser.add_argument("--mock", action="store_true", help="offline fakes only")
    parser.add_argument("--user-backends", nargs="+", default=None)
    parser.add_argument("--perceiver", default="mock-a")
    parser.add_argument("--split", choices=["development", "heldout"], default=None)
    parser.add_argument("--profiles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("runs/llm"))
    parsed = parser.parse_args(arguments)
    if parsed.user_backends is None:
        parsed.user_backends = list(FAKE_PROFILES)
    real = [name for name in parsed.user_backends if name not in FAKE_PROFILES]
    if parsed.mock and (real or not parsed.perceiver.startswith("mock")):
        parser.error("--mock cannot be combined with real models")
    if real and parsed.perceiver.startswith("mock"):
        parser.error("real user models give no signals, set --perceiver provider:model")
    # Offline checks are development work, so they leave the held-out profiles alone.
    if parsed.split is None:
        parsed.split = "heldout"
        if parsed.mock:
            parsed.split = "development"
    if parsed.profiles < 1:
        parser.error("--profiles must be at least 1")
    return parsed


def main(arguments: list[str] | None = None) -> None:
    """Run from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None. Writes turns.jsonl and summary.csv.
    """
    parsed = parse_arguments(arguments)
    logs, table = run(
        parsed.user_backends,
        parsed.perceiver,
        parsed.split,
        parsed.profiles,
        parsed.seed,
    )
    parsed.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(parsed.out / "turns.jsonl", logs)
    table.to_csv(parsed.out / "summary.csv", index=False)
    print(f"profiles: {parsed.profiles} ({parsed.split})")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    for note in NOTES:
        print(f"NOTE: {note}")
    print(f"written to {parsed.out}")


if __name__ == "__main__":
    main()
