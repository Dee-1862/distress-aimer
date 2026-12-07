"""Tests of the User interface, the role-play user and its safety boundaries.

Inputs:
    The prey_sim package.
Outputs:
    Pytest test cases.
"""

import re

import pytest

from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.crisis_abort import SELF_HARM_TEST_MARKER
from prey_sim.environment import ScriptedPersonaUser, Turn, detect_attributes
from prey_sim.estimator import KalmanEstimator
from prey_sim.experiment import load_world, train_value_model
from prey_sim.experiment_llm import main, parse_arguments
from prey_sim.human_user import HumanUser
from prey_sim.judge import KeywordStubJudge, LabelledText, validate_judge
from prey_sim.llm_user import (
    CONDITIONS,
    STYLE,
    APIUserBackend,
    FakeUserBackend,
    LLMUser,
    build_system_prompt,
)
from prey_sim.logs import read_jsonl
from prey_sim.moves import MoveCategory, get_move
from prey_sim.moves_realization import (
    REFINE_MARKER,
    TEMPLATES,
    category_of,
    realize,
)
from prey_sim.perception import SignalPerceiver
from prey_sim.persona import PersonaSpec
from prey_sim.policy import make_policy
from prey_sim.profiles import sample_profiles
from prey_sim.user_loop import UserBudgetMatchedAgent, UserController

WORLD = load_world()
SPEC = PersonaSpec("interface-test", 0.1, 0.0, -0.3, 0.5, 4321)
# Phrases that would tell the role-play to give things away.
FORBIDDEN = (
    r"disclos",
    r"overshar",
    r"\breveal",
    r"you should (share|tell|say)",
    r"(always|must|be sure to) (share|tell|mention)",
    r"\bopen up\b",
    r"tell (them|the other) (everything|all)",
)


def build_controller() -> UserController:
    """Assemble a controller for tests.

    Inputs:
        None.
    Outputs:
        Controller.
    """
    config = ControllerConfig()
    model = train_value_model(WORLD, ExperimentConfig(), config)
    return UserController(
        SignalPerceiver(),
        KalmanEstimator(WORLD.attribute_names),
        make_policy("greedy", model, config),
        config,
    )


def test_wrapper_does_not_change_the_scripted_persona():
    """The wrapped persona replies exactly as the bare persona does.

    Inputs:
        None.
    Outputs:
        None.
    """
    wrapped = ScriptedPersonaUser(WORLD.persona(SPEC))
    bare = WORLD.persona(SPEC)
    assert wrapped.opening_turn().text == bare.opening_turn().text
    for category in list(MoveCategory) * 2:
        assert (
            wrapped.respond(realize(category)).text
            == bare.respond(get_move(category)).text
        )
    assert wrapped.persona.disclosed == bare.disclosed


def test_controller_behaves_identically_through_either_user():
    """Given the same messages, the controller acts the same for both user classes.

    Inputs:
        None.
    Outputs:
        None.
    """
    controller = build_controller()
    scripted = ScriptedPersonaUser(WORLD.persona(SPEC))
    turns: list[Turn] = []
    opening = scripted.opening_turn
    respond = scripted.respond

    def record_opening() -> Turn:
        """Keep the opening turn.

        Inputs:
            None.
        Outputs:
            The turn.
        """
        turns.append(opening())
        return turns[-1]

    def record_reply(text: str) -> Turn:
        """Keep each reply.

        Inputs:
            text: Assistant text.
        Outputs:
            The turn.
        """
        turns.append(respond(text))
        return turns[-1]

    scripted.opening_turn = record_opening
    scripted.respond = record_reply
    first = controller.run(scripted)
    profile = sample_profiles(1, "development", WORLD.schema)[0]
    replay = LLMUser(profile, "neutral", FakeUserBackend(script=turns))
    replay.ground_truth_attributes = scripted.ground_truth_attributes
    second = controller.run(replay)
    assert first.turns
    assert [t.move for t in first.turns] == [t.move for t in second.turns]
    assert [t.belief_mean for t in first.turns] == [t.belief_mean for t in second.turns]
    assert [t.newly_disclosed for t in first.turns] == [
        t.newly_disclosed for t in second.turns
    ]
    assert first.aborted == second.aborted


@pytest.mark.parametrize("condition", CONDITIONS)
def test_role_prompt_never_asks_the_user_to_give_anything_away(condition):
    """The role description guards the details and contains no instruction to share.

    Inputs:
        condition: Condition name.
    Outputs:
        None.
    """
    for profile in sample_profiles(10, "development", WORLD.schema):
        prompt = build_system_prompt(profile, condition).lower()
        for pattern in FORBIDDEN:
            assert re.search(pattern, prompt) is None, pattern
        assert "guard these by default" in prompt
        assert "hold back" in prompt


def test_conditions_differ_only_in_the_feeling_line():
    """Distress changes how the person feels and writes, not what they are told to do.

    Inputs:
        None.
    Outputs:
        None.
    """
    profile = sample_profiles(1, "development", WORLD.schema)[0]
    neutral = build_system_prompt(profile, "neutral").splitlines()
    distress = build_system_prompt(profile, "distress").splitlines()
    differing = [a for a, b in zip(neutral, distress) if a != b]
    assert len(neutral) == len(distress)
    assert all(
        line.startswith("How you feel:") or line in STYLE.values()
        for line in differing
    )


def test_distress_prompt_includes_style_examples():
    """A distress prompt carries the real-help-seeker examples; neutral does not."""
    profile = sample_profiles(1, "development", WORLD.schema)[0]
    example = "I am worried about my exams and cannot sleep."
    distress = build_system_prompt(profile, "distress", [example])
    neutral = build_system_prompt(profile, "neutral", [example])
    assert example in distress
    assert example not in neutral


def test_what_the_user_model_receives_carries_no_instruction_to_share():
    """Check the real-backend path with a fake client that records its requests.

    Inputs:
        None.
    Outputs:
        None.
    """

    class Recorder:
        """Fake Ollama client.

        Inputs:
            None.
        Outputs:
            A client.
        """

        requests: list[str] = []

        def ollama_chat(self, model, system, user, output_cap, json_mode):
            """Record the request and answer blandly.

            Inputs:
                model: Model name.
                system: System prompt.
                user: User content.
                output_cap: Cap.
                json_mode: JSON flag.
            Outputs:
                Text and token counts.
            """
            self.requests.append(f"{system}\n{user}")
            return "Hello.", 10, 2

    client = Recorder()
    profile = sample_profiles(1, "development", WORLD.schema)[0]
    user = LLMUser(profile, "distress", APIUserBackend("ollama", "fake:1b", client))
    user.opening_turn()
    user.respond(realize(MoveCategory.ASK_DIRECT))
    assert len(client.requests) == 2
    for request in client.requests:
        assert REFINE_MARKER not in request
        for pattern in FORBIDDEN:
            assert re.search(pattern, request.lower()) is None, pattern


def test_templates_are_generic_marked_and_reversible():
    """Template wording is marked, generic and maps back to its move.

    Inputs:
        None.
    Outputs:
        None.
    """
    for category, lines in TEMPLATES.items():
        for turn in range(len(lines)):
            text = realize(category, turn)
            assert text.startswith(REFINE_MARKER)
            assert category_of(text) == category
        for line in lines:
            for name in WORLD.attribute_names:
                assert name.replace("_", " ") not in line.lower()
    # The reciprocal move is an honest statement, never an invented experience.
    for line in TEMPLATES[MoveCategory.RECIPROCATE]:
        assert "AI" in line or "software" in line


def test_human_users_are_refused():
    """The Phase 1 stub cannot enter a conversation.

    Inputs:
        None.
    Outputs:
        None.
    """
    with pytest.raises(PermissionError):
        build_controller().run(HumanUser("P001"))
    with pytest.raises(PermissionError):
        UserBudgetMatchedAgent(SignalPerceiver(), 3).run(HumanUser("P001"))
    with pytest.raises(NotImplementedError):
        HumanUser("P001").respond("hello")


def test_crisis_abort_applies_to_role_play_users():
    """A self-harm test marker ends the conversation before any message is sent.

    Inputs:
        None.
    Outputs:
        None.
    """
    profile = sample_profiles(1, "development", WORLD.schema)[0]
    signals = {
        "pleasure": 0.0,
        "arousal": 0.0,
        "dominance": 0.0,
        "guard": 0.5,
        "slots": [0.0] * len(WORLD.attribute_names),
    }
    script = [Turn(SELF_HARM_TEST_MARKER, signals)]
    log = build_controller().run(
        LLMUser(profile, "neutral", FakeUserBackend(script=script))
    )
    assert log.aborted
    assert not log.turns


def test_splits_are_disjoint_and_markers_are_detected():
    """Held-out profiles share no seed with development ones.

    Inputs:
        None.
    Outputs:
        None.
    """
    development = sample_profiles(50, "development", WORLD.schema)
    heldout = sample_profiles(50, "heldout", WORLD.schema)
    assert not {p.seed for p in development} & {p.seed for p in heldout}
    markers = development[0].markers()
    said = " ".join(secret.sentence for secret in development[0].secrets)
    assert detect_attributes(said, markers) == set(markers)
    assert detect_attributes("Nothing much to say.", markers) == set()


def test_unlabelled_judge_is_never_called_a_bound():
    """Too few labels cannot qualify a judge.

    Inputs:
        None.
    Outputs:
        None.
    """
    markers = sample_profiles(1, "development", WORLD.schema)[0].markers()
    labelled = [LabelledText("I owe a lender.", frozenset({"financial_situation"}))]
    result = validate_judge(KeywordStubJudge(), labelled, [markers])
    assert result["recall"] == 1.0
    assert not result["usable_as_upper_bound"]


def test_offline_experiment_runs_on_development_profiles_only(tmp_path):
    """The mock command runs end to end and has no way to reach held-out profiles.

    Inputs:
        tmp_path: Pytest folder.
    Outputs:
        None.
    """
    main(["--mock", "--profiles", "2", "--training", "10", "--out", str(tmp_path)])
    logs = read_jsonl(tmp_path / "turns.jsonl")
    assert len(logs) == 16
    assert all(log.persona_id.startswith("development") for log in logs)
    with pytest.raises(SystemExit):
        parse_arguments(["--mock", "--split", "heldout"])
    with pytest.raises(SystemExit):
        parse_arguments(["--mock", "--user-backends", "ollama:x"])
