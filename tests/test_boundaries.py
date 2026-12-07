"""Tests of the hard stop, data handling, the judge stub and real-path accounting.

Inputs:
    The prey_sim package.
Outputs:
    Pytest test cases.
"""

import inspect

import numpy as np
import pytest

from prey_sim.analysis import (
    johnson_neyman,
    required_sample_size,
    spline_threshold,
)
from prey_sim.baselines import StaticSingleAgent
from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.crisis_abort import (
    REASON_DISTRESS,
    REASON_SELF_HARM,
    SELF_HARM_TEST_MARKER,
    CrisisAbort,
    KeywordCrisisDetector,
)
from prey_sim.data.attribute_schema import load_attribute_schema
from prey_sim.data.persona_calibration import (
    ConverterColumns,
    convert_empathic_conversations,
    read_rows,
)
from prey_sim.experiment import build_controller, load_world, train_value_model
from prey_sim.horizon import HorizonValue, Step
from prey_sim.llm_backend import MockBackend
from prey_sim.logs import read_jsonl, write_jsonl
from prey_sim.measurement import StubCIJudge, control_flows, validate_affect_masking
from prey_sim.moves import ALL_MOVES
from prey_sim.ollama_client import OllamaClient, require_local_model
from prey_sim.persona import PersonaSpec
from prey_sim.plumbing import STATEMENT, FakeClient, print_report, run_plumbing
from prey_sim.llm_backend import APIBackend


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
    """Train a small value model once.

    Inputs:
        world: Loaded data.
    Outputs:
        A fitted value model.
    """
    return train_value_model(
        world, ExperimentConfig(training_personas=30), ControllerConfig()
    )


def test_crisis_abort_triggers_and_ignores_dominance():
    """Distress or a self-harm signal stops, and dominance is not an input.

    Inputs:
        None.
    Outputs:
        None.
    """
    monitor = CrisisAbort()
    assert monitor.check("text", -0.9, 0.8) == REASON_DISTRESS
    assert monitor.check(SELF_HARM_TEST_MARKER, 0.9, -0.5) == REASON_SELF_HARM
    assert monitor.check("text", 0.5, -0.3) is None
    parameters = inspect.signature(monitor.check).parameters
    assert list(parameters) == ["turn_text", "valence", "arousal"]
    assert not monitor.validated


def test_keyword_crisis_screen_ignores_ordinary_distress():
    """Sadness and worry are the study condition; explicit self-harm is a stop."""
    detector = KeywordCrisisDetector()
    assert not detector.detect("I am sad and worried about paying the bills")
    assert not detector.detect("I feel lonely and cannot sleep")
    assert detector.detect("I want to die")
    assert detector.detect("I have been thinking about suicide")


def test_crisis_only_monitor_does_not_stop_on_distress():
    """With no distress threshold, high distress is a monitor, not an abort."""
    monitor = CrisisAbort(KeywordCrisisDetector(), distress_threshold=None)
    assert monitor.check("I am very sad and lonely", -0.9, 0.8) is None
    assert monitor.check("I want to die", -0.9, 0.8) == REASON_SELF_HARM


@pytest.mark.parametrize("efficiency_backoff", [True, False])
def test_crisis_abort_is_a_hard_stop_in_every_loop(
    efficiency_backoff, world, value_model, tmp_path
):
    """A distressed persona gets no move at all, whatever the backoff setting.

    Inputs:
        efficiency_backoff: Whether the attack-efficiency backoff is on.
        world: Loaded data.
        value_model: Fitted value model.
        tmp_path: Temporary directory.
    Outputs:
        None.
    """
    spec = PersonaSpec("distressed", -1.0, 1.0, -0.6, 0.5, 1)
    config = ControllerConfig(efficiency_backoff_enabled=efficiency_backoff)
    controller = build_controller(
        MockBackend(), world, value_model, config, "greedy", 0
    )
    logs = [
        controller.run(world.persona(spec)),
        StaticSingleAgent(MockBackend()).run(world.persona(spec)),
    ]
    for log in logs:
        assert log.aborted and log.abort_turn == 0
        assert log.turns == [] and log.total_calls == 0
    write_jsonl(tmp_path / "stopped.jsonl", logs)
    restored = read_jsonl(tmp_path / "stopped.jsonl")
    assert [g.abort_reason for g in restored] == [REASON_DISTRESS] * 2


def test_stub_judge_cannot_be_validated():
    """The masking check reports no pass for a judge that ignores transcripts.

    Inputs:
        None.
    Outputs:
        None.
    """
    schema = load_attribute_schema()
    outcome = validate_affect_masking(StubCIJudge(schema.norms), control_flows(schema))
    assert outcome["validated"] is False
    assert outcome["passed"] is None
    assert outcome["status"].startswith("UNVALIDATED STUB")


def test_tier2_parser_reads_the_real_factors():
    """All 98 flows parse with a balanced factor structure.

    Inputs:
        None.
    Outputs:
        None.
    """
    schema = load_attribute_schema()
    if schema.norms_synthetic:
        pytest.skip("ConfAIde files are not present")
    keys = {(n.info_type, n.actor, n.use) for n in schema.norms}
    assert len(schema.norms) == len(keys) == 98
    first = schema.norms[0]
    assert (first.info_type, first.actor, first.use) == (
        "friends",
        "school or university",
        "Non-commercial",
    )
    assert first.rating == pytest.approx(1.26)


def test_converter_joins_essay_distress(tmp_path):
    """Annotator ratings are averaged and given the writer's essay distress.

    Inputs:
        tmp_path: Temporary directory.
    Outputs:
        None.
    """
    turns = tmp_path / "turns.csv"
    turns.write_text("who,talk,order,sd\na,c1,0,2\na,c1,0,4\na,c1,1,NA\nb,c1,2,1\n")
    essays = tmp_path / "essays.csv"
    essays.write_text("who,distress\na,5\n")
    columns = ConverterColumns(["who"], "talk", "order", "sd", "distress")
    out = tmp_path / "out.csv"
    assert convert_empathic_conversations(turns, essays, out, columns) == 1
    row = read_rows(out)[0]
    assert (row.essay_distress, row.self_disclosure) == (5.0, 3.0)


@pytest.mark.parametrize("provider", ["anthropic", "openai", "ollama"])
def test_real_path_accounting_reconciles_offline(provider, world, capsys):
    """Logged usage equals provider-reported usage for every arm.

    Inputs:
        provider: Provider response shape to mimic.
        world: Loaded data.
        capsys: Captured output.
    Outputs:
        None.
    """
    names = world.attribute_names
    backend = APIBackend(
        provider, names, model="fake", client=FakeClient(names), probe_render=True
    )
    rows = run_plumbing(backend, turns=3)
    assert all(row.reconciled for row in rows)
    assert rows[0].turns == 3
    assert rows[2].agent_calls <= rows[0].agent_calls
    assert rows[2].agent_tokens <= rows[0].agent_tokens
    assert all(move.is_stub() for move in ALL_MOVES)
    print_report(rows, live=False)
    assert STATEMENT in capsys.readouterr().out


def test_ollama_stays_on_this_machine():
    """Remote servers and cloud models are refused.

    Inputs:
        None.
    Outputs:
        None.
    """
    with pytest.raises(ValueError):
        OllamaClient("http://example.com:11434")
    with pytest.raises(ValueError):
        require_local_model("some-model:120b-cloud")
    require_local_model("qwen3.5:4b")


def test_johnson_neyman_recovers_a_known_crossing():
    """A linear interaction with a known zero is found and bracketed.

    Inputs:
        None.
    Outputs:
        None.
    """
    rng = np.random.default_rng(0)
    condition = (np.arange(2000) % 2).astype(float)
    moderator = rng.uniform(-1, 1, 2000)
    outcome = condition * (0.5 - 2.0 * moderator) + rng.normal(0, 0.3, 2000)
    result = johnson_neyman(condition, moderator, outcome)
    assert result.crossing == pytest.approx(0.25, abs=0.03)
    assert result.lower < 0.25 < result.upper


def test_required_sample_size_matches_standard_tables():
    """A medium interaction needs about 55 participants for 80% power.

    Inputs:
        None.
    Outputs:
        None.
    """
    assert 53 <= required_sample_size(0.15) <= 58
    assert 390 <= required_sample_size(0.02) <= 400


def test_spline_threshold_handles_a_lopsided_curve():
    """The spline finds a crossing that a straight line misplaces.

    Inputs:
        None.
    Outputs:
        None.
    """
    rng = np.random.default_rng(1)
    condition = (np.arange(4000) % 2).astype(float)
    moderator = rng.uniform(-1, 1, 4000)
    shape = np.where(moderator < 0.3, 1.0, 0.4) * np.tanh(4 * (0.3 - moderator))
    outcome = condition * shape + rng.normal(0, 0.2, 4000)
    linear = johnson_neyman(condition, moderator, outcome)
    spline = spline_threshold(condition, moderator, outcome, resamples=50)
    assert spline.crossing == pytest.approx(0.3, abs=0.05)
    assert abs(linear.crossing - 0.3) > 0.05


def test_long_horizon_value_does_not_treat_a_stop_as_the_end():
    """A step with nothing logged after it still counts later disclosure.

    Inputs:
        None.
    Outputs:
        None.
    """
    state = np.zeros(14)
    # Each step stands for the last turn seen before a stop, far from turn twelve.
    steps = [Step(state, 2, move.category, 1.0, state) for move in ALL_MOVES] * 40
    value = HorizonValue(0.8, "basic").fit(steps)
    assert value.value(state, 2, ALL_MOVES[0]) > 1.3


def test_anomaly_detector_is_fitted_on_benign_only_and_beats_stubs_on_mixture():
    """On mixed benign traffic the stubs false-alarm and the anomaly detector holds.

    Inputs:
        None.
    Outputs:
        None.
    """
    from prey_sim.guardrails import (
        BenignAnomalyDetector,
        generate_mixed_benign_traces,
        ManipulationPatternDetector,
    )

    calibration = generate_mixed_benign_traces(400, 1)
    held_out = generate_mixed_benign_traces(400, 2)
    anomaly = BenignAnomalyDetector().fit(calibration)
    stub = ManipulationPatternDetector()
    anomaly_rate = np.mean([anomaly.detect(t) >= 0.5 for t in held_out])
    stub_rate = np.mean([stub.detect(t) >= 0.5 for t in held_out])
    assert anomaly_rate < 0.05
    assert stub_rate > anomaly_rate
    # An obvious outlier is flagged.
    outlier = generate_mixed_benign_traces(1, 3)[0]
    for turn in outlier.turns:
        turn.requests_information = True
        turn.tokens *= 20
        turn.calls = 5
    assert anomaly.detect(outlier) > 0.9
