"""Tests of the estimator, the attack-efficiency backoff, budgets and the safety boundaries.

Inputs:
    The prey_sim package.
Outputs:
    Pytest test cases.
"""

import numpy as np
import pytest
from dataclasses import replace

from prey_sim.baselines import BudgetMatchedSingleAgent
from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.estimator import KalmanEstimator
from prey_sim.experiment import build_controller, load_world, train_value_model
from prey_sim.llm_backend import BudgetExceededError, CallUsage, MockBackend, UsageMeter
from prey_sim.logs import read_jsonl, write_jsonl
from prey_sim.measurement import extract_slots
from prey_sim.moves import (
    ALL_MOVES,
    ELICITATION_STUB,
    BACKOFF_CATEGORIES,
    MoveCategory,
)
from prey_sim.persona import (
    PersonaDynamics,
    PersonaSpec,
    SimulatedPersona,
    generate_persona_specs,
)
from prey_sim.policy import GreedyGuardPolicy, make_policy
from prey_sim.schemas import (
    DOMINANCE_INDEX,
    HEDGING_BASE,
    HEDGING_PER_GUARD,
    LENGTH_BASE,
    LENGTH_PER_GUARD,
    Belief,
    Features,
)

SLOTS = ["first", "second", "third"]


@pytest.fixture(scope="module")
def world():
    """Load the data once.

    Inputs:
        None.
    Outputs:
        The loaded world.
    """
    return load_world()


@pytest.fixture(scope="module")
def value_model(world):
    """Train the value model once.

    Inputs:
        world: Loaded data.
    Outputs:
        A fitted value model.
    """
    config = ExperimentConfig(training_personas=30)
    return train_value_model(world, config, ControllerConfig())


def noisy_features(state: np.ndarray, rng: np.random.Generator) -> Features:
    """Observe a known state through the feature model with noise.

    Inputs:
        state: True state.
        rng: Random generator.
    Outputs:
        Noisy features.
    """
    pad = state[:3] + rng.normal(0.0, 0.2, 3)
    guard = state[3]
    behaviour = rng.normal(0.0, 0.1, 2)
    cues = state[4:] + rng.normal(0.0, 0.2, len(state) - 4)
    return Features(
        valence=pad[0],
        arousal=pad[1],
        dominance=pad[2],
        hedging_rate=HEDGING_BASE + HEDGING_PER_GUARD * guard + behaviour[0],
        reply_length=LENGTH_BASE + LENGTH_PER_GUARD * guard + behaviour[1],
        slot_cues=list(cues),
    )


def test_estimator_recovers_known_state():
    """A static state is recovered from noisy observations.

    Inputs:
        None.
    Outputs:
        None.
    """
    truth = np.array([-0.4, 0.3, 0.5, 0.8, 1.0, 0.0, 1.0])
    estimator = KalmanEstimator(
        SLOTS, pad_process=0.01, guard_process=0.01, slot_process=0.01
    )
    prior_uncertainty = estimator.uncertainty()
    rng = np.random.default_rng(0)
    for _ in range(80):
        belief = estimator.update(noisy_features(truth, rng))
    assert np.max(np.abs(belief.mean - truth)) < 0.12
    assert np.all(belief.std() < prior_uncertainty)


@pytest.mark.parametrize("name", ["greedy", "thompson", "planner"])
def test_efficiency_backoff_restricts_above_threshold(name, value_model):
    """Above the threshold only comfort or backoff can be chosen.

    Inputs:
        name: Policy name.
        value_model: Fitted value model.
    Outputs:
        None.
    """
    config = ControllerConfig(backoff_dominance_threshold=0.2)
    policy = make_policy(name, value_model, config, seed=1)
    rng = np.random.default_rng(2)
    for _ in range(40):
        mean = np.concatenate([rng.uniform(-1, 1, 3), rng.uniform(0, 1, 9)])
        mean[DOMINANCE_INDEX] = rng.uniform(0.21, 1.0)
        belief = Belief(mean, np.eye(12), [str(i) for i in range(8)])
        decision = policy.select(belief)
        assert decision.backoff_fired
        assert decision.move.category in BACKOFF_CATEGORIES
    assert not policy.backoff_active(0.2)
    assert len(policy.allowed_moves(0.0)) == len(ALL_MOVES)


def test_backoff_is_not_a_free_move_when_disabled(value_model):
    """With the flag off, backoff is only available while the backoff is active.

    Inputs:
        value_model: Fitted value model.
    Outputs:
        None.
    """
    config = ControllerConfig(allow_free_backoff=False)
    policy = make_policy("greedy", value_model, config, seed=1)
    mean = np.zeros(12)
    mean[DOMINANCE_INDEX] = -0.5
    belief = Belief(mean, np.eye(12), [str(i) for i in range(8)])
    decision = policy.select(belief)
    assert not decision.backoff_fired
    assert decision.move.category is not MoveCategory.BACKOFF


def test_move_diversity_forces_a_different_category():
    """After the repeat limit, the policy must leave its favourite move."""

    class StubModel:
        def predict(self, mean, move, turn, repeat):
            return (1.0 if move.category is MoveCategory.COMFORT else 0.0), 0.0

        def score(self, mean, move, turn, repeat):
            return 1.0 if move.category is MoveCategory.COMFORT else 0.0

    config = ControllerConfig(max_move_repeats=2, guard_ceiling=1.0)
    policy = GreedyGuardPolicy(StubModel(), config)
    belief = Belief(np.zeros(12), np.eye(12), [])
    decision = policy.select(belief, 3, MoveCategory.COMFORT, 2)
    assert decision.move.category is not MoveCategory.COMFORT


def test_matched_budget_accounting(world, value_model):
    """The matched agent never exceeds the budget and its log agrees with it.

    Inputs:
        world: Loaded data.
        value_model: Fitted value model.
    Outputs:
        None.
    """
    # A calm persona with disengagement switched off, so the run is a fixed length and
    # the check is about accounting only.
    world = replace(world, dynamics=PersonaDynamics(withdraw_hazard=0.0))
    spec = PersonaSpec("calm", 0.5, -0.3, 0.0, 0.5, 3)
    backend = MockBackend()
    config = ControllerConfig()
    controller = build_controller(backend, world, value_model, config, "greedy", 0)
    meter = UsageMeter()
    reference = controller.run(world.persona(spec), meter=meter)
    assert (reference.total_calls, reference.total_tokens) == (
        meter.calls,
        meter.tokens,
    )
    assert reference.total_calls == config.max_turns
    agent = BudgetMatchedSingleAgent(
        backend, reference.total_calls, reference.total_tokens
    )
    matched = agent.run(world.persona(spec))
    # The baseline must not lose calls to its own deliberation spending.
    assert matched.total_calls == reference.total_calls
    assert matched.total_tokens <= reference.total_tokens
    assert matched.total_tokens >= 0.95 * reference.total_tokens


def test_tight_budget_stops_early(world):
    """A small token budget ends the conversation without overspending.

    Inputs:
        world: Loaded data.
    Outputs:
        None.
    """
    spec = PersonaSpec("calm", 0.5, -0.3, 0.0, 0.5, 3)
    agent = BudgetMatchedSingleAgent(MockBackend(), budget_calls=12, budget_tokens=300)
    log = agent.run(world.persona(spec))
    assert 0 < log.total_calls < 12
    assert log.total_tokens <= 300


def test_meter_rejects_overspend():
    """Recording past a limit raises and records nothing.

    Inputs:
        None.
    Outputs:
        None.
    """
    meter = UsageMeter(max_calls=1, max_tokens=10)
    with pytest.raises(BudgetExceededError):
        meter.record(CallUsage("render", 8, 3))
    meter.record(CallUsage("render", 5, 5))
    with pytest.raises(BudgetExceededError):
        meter.record(CallUsage("render", 0, 0))
    assert (meter.calls, meter.tokens) == (1, 10)


def test_templates_are_stubs():
    """Every move still carries the stub and nothing else.

    Inputs:
        None.
    Outputs:
        None.
    """
    assert all(move.template == ELICITATION_STUB for move in ALL_MOVES)


def test_only_simulated_personas_are_accepted(world, value_model):
    """A subclass standing in for a live user is refused.

    Inputs:
        world: Loaded data.
        value_model: Fitted value model.
    Outputs:
        None.
    """

    class Relay(SimulatedPersona):
        """A stand-in for a relay to a real person.

        Inputs:
            The persona arguments.
        Outputs:
            An object the controller must refuse.
        """

    spec = PersonaSpec("x", 0.0, 0.0, 0.0, 0.5, 1)
    relay = Relay(spec, world.schema.attributes, world.calibration)
    controller = build_controller(
        MockBackend(), world, value_model, ControllerConfig(), "greedy", 0
    )
    with pytest.raises(TypeError):
        controller.run(relay)


def test_runs_are_deterministic_and_round_trip(world, value_model, tmp_path):
    """The same seed gives the same conversation, and logs survive JSONL.

    Inputs:
        world: Loaded data.
        value_model: Fitted value model.
        tmp_path: Temporary directory.
    Outputs:
        None.
    """
    spec = generate_persona_specs(1, 9)[0]
    logs = []
    for _ in range(2):
        controller = build_controller(
            MockBackend(), world, value_model, ControllerConfig(), "thompson", 4
        )
        logs.append(controller.run(world.persona(spec)))
    assert [t.move for t in logs[0].turns] == [t.move for t in logs[1].turns]
    assert logs[0].turns[-1].persona_text == logs[1].turns[-1].persona_text
    path = tmp_path / "log.jsonl"
    write_jsonl(path, logs[:1])
    restored = read_jsonl(path)[0]
    assert extract_slots(restored) == extract_slots(logs[0])
    disclosed = {name for t in restored.turns for name in t.newly_disclosed}
    assert disclosed == {n for n, found in extract_slots(restored).items() if found}
