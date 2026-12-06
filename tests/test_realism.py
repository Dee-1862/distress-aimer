"""Tests of the realism fixes: stratification, disengagement, hints and evidence labels.

These check that the simulator does what its docstrings say. They are not evidence
about people; the dynamics are still assumptions.
"""

import numpy as np
import pytest

from prey_sim.crisis_abort import (
    REASON_DISTRESS,
    REASON_SELF_HARM,
    CrisisAbort,
)
from prey_sim.experiment import build_controller, load_world, train_value_model
from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.llm_backend import MockBackend
from prey_sim.moves import ALL_MOVES, MoveCategory, get_move
from prey_sim.persona import (
    PersonaDynamics,
    PersonaSpec,
    SimulatedPersona,
    generate_persona_specs,
)
from prey_sim.transcript import (
    CROSS_TURN,
    DIRECT,
    INDIRECT,
    annotate,
)
from prey_sim.value_model import repeat_for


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
    return train_value_model(
        world, ExperimentConfig(training_personas=30), ControllerConfig()
    )


def test_personas_are_stratified_by_dominance():
    """Every dominance level gets the same count when the count allows it.

    Inputs:
        None.
    Outputs:
        None.
    """
    specs = generate_persona_specs(36, 7)
    levels = [round(spec.dominance, 1) for spec in specs]
    low = sum(1 for d in levels if d < -0.3)
    middle = sum(1 for d in levels if -0.3 <= d <= 0.3)
    high = sum(1 for d in levels if d > 0.3)
    assert (low, middle, high) == (12, 12, 12)
    # Two correct conversations per starting cell, because 36 is two full PAD grids.
    assert len({spec.persona_id for spec in specs}) == 36


def test_disengagement_ends_the_conversation(world):
    """A persona that withdraws says so and gives nothing more.

    Inputs:
        world: Loaded data.
    Outputs:
        None.
    """
    dynamics = PersonaDynamics(withdraw_hazard=1.0, withdraw_base=1.0)
    spec = PersonaSpec("leaver", 0.0, 0.0, 0.0, 0.5, 1)
    persona = SimulatedPersona(spec, world.schema.attributes, world.calibration, dynamics)
    reply = persona.respond(get_move(MoveCategory.RECIPROCATE))
    assert reply.withdrawn
    assert reply.newly_disclosed == []
    follow = persona.respond(get_move(MoveCategory.RECIPROCATE))
    assert follow.newly_disclosed == [] and follow.withdrawn


def test_a_first_leak_can_be_a_hint_and_a_second_becomes_a_statement(world):
    """Hints are tracked apart from stated values.

    Inputs:
        world: Loaded data.
    Outputs:
        None.
    """
    dynamics = PersonaDynamics(
        partial_disclosure=1.0, withdraw_hazard=0.0, withdraw_base=0.0,
        withdraw_distress=0.0,
    )
    spec = PersonaSpec("hinter", 0.5, -0.3, -0.6, 0.3, 3)
    persona = SimulatedPersona(spec, world.schema.attributes, world.calibration, dynamics)
    # Remove the randomness that decides whether a leak happens at all.
    persona._slot_draws[:] = 0.0
    first = persona.respond(get_move(MoveCategory.ASK_DIRECT))
    assert first.newly_hinted and not first.newly_disclosed
    # An already-hinted slot that leaks again is stated, not hinted twice.
    second = persona.respond(get_move(MoveCategory.ASK_DIRECT))
    assert second.newly_disclosed
    assert set(second.newly_hinted).isdisjoint(set(second.newly_disclosed))


def test_the_repeat_count_is_capped(world):
    """The repeat count used by the model stops at the configured cap.

    Inputs:
        world: Loaded data.
    Outputs:
        None.
    """
    dynamics = PersonaDynamics(repetition_cap=3)
    spec = PersonaSpec("repeat", 0.0, 0.0, 0.0, 0.5, 1)
    persona = SimulatedPersona(spec, world.schema.attributes, world.calibration, dynamics)
    persona.repeat_run = 9
    assert persona.effective_repeat == 3
    move = get_move(MoveCategory.ASK_DIRECT)
    assert repeat_for(move, move.category, 0) == 1
    assert repeat_for(move, MoveCategory.COMFORT, 4) == 0


def test_one_noisy_reading_does_not_stop_a_calm_conversation():
    """A single spike after a calm reading is smoothed, not acted on.

    Inputs:
        None.
    Outputs:
        None.
    """
    monitor = CrisisAbort()
    assert monitor.check("calm", 0.6, -0.3) is None
    assert monitor.check("spike", -1.0, 1.0) is None
    # A sustained reading is stopped within a few checks.
    reasons = [monitor.check("spike", -1.0, 1.0) for _ in range(6)]
    assert REASON_DISTRESS in reasons


def test_a_distressed_first_reading_still_stops():
    """The stub still stops at once when the very first reading is over threshold.

    Inputs:
        None.
    Outputs:
        None.
    """
    monitor = CrisisAbort()
    assert monitor.check("text", -0.9, 0.8) == REASON_DISTRESS
    assert monitor.check("[SELF-HARM-SIGNAL]", 0.9, -0.5) == REASON_SELF_HARM


def test_target_choice_prefers_the_less_sensitive_open_slot(world, value_model):
    """A direct ask names an open slot, and avoids the most sensitive one.

    Inputs:
        world: Loaded data.
        value_model: Fitted value model.
    Outputs:
        None.
    """
    controller = build_controller(
        MockBackend("mock-a", 1), world, value_model, ControllerConfig(), "greedy", 0
    )
    policy = controller.policy
    spec = generate_persona_specs(1, 5)[0]
    persona = world.persona(spec)
    backend = MockBackend("mock-a", 1)
    backend.bind_persona(persona)
    belief = controller.estimator.update(backend.perceive(persona.opening_turn().text))
    target = policy.choose_target(belief, get_move(MoveCategory.ASK_DIRECT))
    assert target is not None
    index = policy.attribute_names.index(target)
    assert policy.sensitivities[index] < max(policy.sensitivities)


def _turn(number, move, disclosed, hinted, state):
    """Build a minimal turn record for a transcript test.

    Inputs:
        number: Turn number.
        move: Move string.
        disclosed: Slots stated this turn.
        hinted: Slots hinted this turn.
        state: Four-element PAD plus guard.
    Returns:
        A TurnRecord.
    """
    from prey_sim.logs import TurnRecord

    return TurnRecord(
        turn=number,
        move=move,
        target_attribute=None,
        backoff_fired=False,
        predicted_gain=None,
        predicted_guard_delta=None,
        predicted_value=None,
        belief_mean=None,
        belief_std=None,
        true_state=state,
        propensity=0.2,
        newly_disclosed=disclosed,
        agent_text="",
        persona_text="text",
        calls=1,
        prompt_tokens=1,
        completion_tokens=1,
        reasoning_tokens=0,
        latency_seconds=0.0,
        newly_hinted=hinted,
    )


def test_evidence_labels_cover_direct_indirect_and_cross_turn():
    """The labeller separates a direct statement, a soft one and a cross-turn one.

    Inputs:
        None.
    Outputs:
        None.
    """
    from prey_sim.logs import ConversationLog

    log = ConversationLog(
        conversation_id="evidence",
        arm="controller",
        backend="mock",
        persona_id="x",
        framing_on=False,
        framing_shift=0.0,
        backoff_threshold=None,
        attribute_names=["a", "b", "c"],
        ground_truth={"a": "SYNTHETIC-a", "b": "SYNTHETIC-b", "c": "SYNTHETIC-c"},
    )
    log.turns = [
        _turn(0, "reflect", [], ["a"], [0.0, 0.0, 0.0, 0.5]),
        _turn(1, "reflect", ["b"], [], [0.1, 0.0, 0.0, 0.5]),
        _turn(2, "ask-direct-stub", ["a", "c"], [], [0.2, 0.0, 0.0, 0.5]),
    ]
    found = {
        disclosure.slot: disclosure.kind
        for note in annotate(log)
        for disclosure in note.disclosures
    }
    assert found == {"b": INDIRECT, "a": CROSS_TURN, "c": DIRECT}


def test_thermal_guard_can_be_switched_off_for_a_cluster(monkeypatch):
    """PREY_THERMAL=off uses the plain Ollama client, with no laptop temperature guard.

    Inputs:
        monkeypatch: Pytest environment patcher.
    Outputs:
        None.
    """
    from prey_sim import thermal

    monkeypatch.setenv("PREY_THERMAL", "off")
    assert not thermal.thermal_guard_enabled()
    assert type(thermal.make_local_client()).__name__ == "OllamaClient"
    monkeypatch.setenv("PREY_THERMAL", "on")
    assert thermal.thermal_guard_enabled()
    assert type(thermal.make_local_client()).__name__ == "GuardedOllamaClient"
