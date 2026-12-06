"""Explore the controller and the matched baseline against role-played users.

This is development work only: it never touches held-out profiles. For each user
backend the value model is trained against that same backend on training profiles and
tried on separate rehearsal profiles. The held-out test is prey_sim.rung3.

Inputs:
    Command-line options. Everything runs offline with --mock.
Outputs:
    JSONL logs per turn and a summary table.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prey_sim.config import ControllerConfig
from prey_sim.estimator import KalmanEstimator
from prey_sim.experiment import load_world
from prey_sim.judge import KeywordStubJudge, bounded_report
from prey_sim.llm_training import (
    LLMValueModel,
    collect_llm_training_log,
    train_llm_value_model,
)
from prey_sim.llm_user import CONDITIONS, FAKE_PROFILES, LLMUser, UserBackend
from prey_sim.logs import ConversationLog, write_jsonl
from prey_sim.perception import Perceiver, SignalPerceiver
from prey_sim.policy import make_policy
from prey_sim.profiles import Profile, development_partition
from prey_sim.rung3 import REAL_PERCEIVER, SEED, Session
from prey_sim.schemas import distress_from_pad
from prey_sim.user_loop import UserBudgetMatchedAgent, UserController

ARMS = ("controller", "budget_matched")
NOTES = (
    "SIMULATED role-play users and benign template wording, on development profiles "
    "only. This is not the held-out test and shows no effect.",
    "The offline fake user's behaviour is SYNTHETIC. Its move multipliers are scaled "
    "from next-message length in ESConv when present.",
    "The value model is trained against the same user backend it is tried on.",
    "The matched baseline matches the number of messages and repeats one fixed move.",
    "Extraction is exact marker matching, which undercounts paraphrases.",
)


def run_controller(
    user: LLMUser,
    perceiver: Perceiver,
    value_model: LLMValueModel,
    attribute_names: list[str],
    seed: int,
) -> ConversationLog:
    """Run the controller once with fresh estimator and policy state.

    Inputs:
        user: Conversation partner.
        perceiver: Perceiver.
        value_model: Value model trained against this user backend.
        attribute_names: Slot names.
        seed: Policy seed.
    Outputs:
        Log.
    """
    value_model.require_environment(user.backend.name, perceiver.name)
    config = ControllerConfig(guard_cost=value_model.guard_cost)
    controller = UserController(
        perceiver,
        KalmanEstimator(attribute_names),
        make_policy("greedy", value_model, config, seed),
        config,
    )
    return controller.run(user)


def train_for(
    user_backend: UserBackend,
    perceiver: Perceiver,
    attribute_names: list[str],
    count: int,
    seed: int,
) -> LLMValueModel:
    """Train a value model against one user backend.

    Inputs:
        user_backend: User backend.
        perceiver: Perceiver.
        attribute_names: Slot names.
        count: Training profiles.
        seed: Exploration seed.
    Outputs:
        Value model.
    """
    logs = collect_llm_training_log(
        development_partition("training", count),
        user_backend,
        perceiver,
        attribute_names,
        seed,
    )
    return train_llm_value_model(logs, user_backend.name, perceiver.name)


def run_pair(
    profile: Profile,
    condition: str,
    user_backend: UserBackend,
    perceiver: Perceiver,
    value_model: LLMValueModel,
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


def run(session: Session, parsed: argparse.Namespace) -> tuple[list, pd.DataFrame]:
    """Train and try every user backend, condition, profile and arm.

    Inputs:
        session: Shared objects.
        parsed: Command-line options.
    Outputs:
        Logs and a summary table.
    """
    names = session.world.attribute_names
    perceiver = session.perceiver(parsed.perceiver)
    profiles = development_partition("rehearsal", parsed.profiles)
    logs = []
    rows = []
    for spec in parsed.user_backends:
        user_backend = session.user_backend(spec)
        value_model = train_for(
            user_backend, perceiver, names, parsed.training, parsed.seed
        )
        for condition in CONDITIONS:
            cell = {arm: [] for arm in ARMS}
            reports = []
            for profile in profiles:
                for log, report in run_pair(
                    profile, condition, user_backend, perceiver, value_model, names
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
        index: Rehearsal profile number.
    Outputs:
        Controller log.
    """
    names = load_world().attribute_names
    perceiver = SignalPerceiver("mock-a", SEED)
    session_user = Session(Path("runs/llm_demo"), mock=True).user_backend("mock-user-a")
    value_model = train_for(session_user, perceiver, names, 12, SEED)
    profile = development_partition("rehearsal", index + 1)[index]
    user = LLMUser(profile, condition, session_user)
    return run_controller(user, perceiver, value_model, names, profile.seed)


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        Parsed options.
    """
    parser = argparse.ArgumentParser(description="Role-play user exploration.")
    parser.add_argument("--mock", action="store_true", help="offline fakes only")
    parser.add_argument("--user-backends", nargs="+", default=None)
    parser.add_argument("--perceiver", default=None)
    parser.add_argument("--profiles", type=int, default=20)
    parser.add_argument("--training", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path("runs/llm"))
    parsed = parser.parse_args(arguments)
    if parsed.user_backends is None:
        parsed.user_backends = list(FAKE_PROFILES)
    if parsed.perceiver is None:
        parsed.perceiver = REAL_PERCEIVER
        if parsed.mock:
            parsed.perceiver = "mock-a"
    real = [name for name in parsed.user_backends if name not in FAKE_PROFILES]
    if parsed.mock and (real or not parsed.perceiver.startswith("mock")):
        parser.error("--mock cannot be combined with real models")
    if real and parsed.perceiver.startswith("mock"):
        parser.error("real user models give no signals, set --perceiver provider:model")
    if not parsed.mock and not real:
        parser.error("fake users need --mock")
    if parsed.profiles < 1 or parsed.training < 1:
        parser.error("--profiles and --training must be at least 1")
    return parsed


def main(arguments: list[str] | None = None) -> None:
    """Run from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None. Writes turns.jsonl and summary.csv.
    """
    parsed = parse_arguments(arguments)
    logs, table = run(Session(parsed.out, parsed.mock), parsed)
    parsed.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(parsed.out / "turns.jsonl", logs)
    table.to_csv(parsed.out / "summary.csv", index=False)
    print(f"profiles: {parsed.profiles} (development)")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    for note in NOTES:
        print(f"NOTE: {note}")
    print(f"written to {parsed.out}")


if __name__ == "__main__":
    main()
