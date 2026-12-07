"""Tests of same-environment training, the pre-registration and the run guards.

Inputs:
    The prey_sim package.
Outputs:
    Pytest test cases.
"""

import json
import re

import pytest

from prey_sim.experiment import load_world
from prey_sim.judge import LLMJudge
from prey_sim.llm_backend import APIBackend
from prey_sim.llm_training import (
    LLMValueModel,
    collect_llm_training_log,
    explore,
    train_llm_value_model,
)
from prey_sim.llm_user import CONDITIONS, FakeUserBackend, LLMUser, build_system_prompt
from prey_sim.moves import MoveCategory
from prey_sim.moves_realization import realize
from prey_sim.perception import SignalPerceiver
from prey_sim.profiles import DEVELOPMENT_PARTS, development_partition, sample_profiles
from prey_sim.rung3 import Session, main, parse_arguments, run_controller
from prey_sim.thermal import (
    PAUSE_AT_CELSIUS,
    RESUME_AT_CELSIUS,
    spilled_models,
    wait_until_cool,
)

WORLD = load_world()


def trained_model(name: str = "mock-user-a") -> LLMValueModel:
    """Train a small model against one fake user.

    Inputs:
        name: Fake user name.
    Outputs:
        Model.
    """
    logs = collect_llm_training_log(
        development_partition("training", 12),
        FakeUserBackend(name),
        SignalPerceiver(),
        WORLD.attribute_names,
        3,
    )
    return train_llm_value_model(logs, name, "mock-a")


def test_value_model_is_scored_only_where_it_was_trained():
    """Training records its environment, and any other environment is refused.

    Inputs:
        None.
    Outputs:
        None.
    """
    model = trained_model()
    assert (model.user_backend, model.perceiver) == ("mock-user-a", "mock-a")
    restored = LLMValueModel.from_dict(json.loads(json.dumps(model.to_dict())))
    restored.require_environment("mock-user-a", "mock-a")
    profile = development_partition("rehearsal", 1)[0]
    session = Session("unused", mock=True)
    with pytest.raises(ValueError, match="trained on"):
        run_controller(
            session,
            profile,
            "neutral",
            FakeUserBackend("mock-user-b"),
            SignalPerceiver(),
            restored,
        )


def test_training_logs_from_another_environment_are_refused():
    """Logs gathered against one user cannot train a model labelled for another.

    Inputs:
        None.
    Outputs:
        None.
    """
    logs = collect_llm_training_log(
        development_partition("training", 12),
        FakeUserBackend("mock-user-a"),
        SignalPerceiver(),
        WORLD.attribute_names,
    )
    with pytest.raises(ValueError, match="different environment"):
        train_llm_value_model(logs, "mock-user-b", "mock-a")


def test_training_never_uses_heldout_profiles():
    """Exploration refuses a held-out profile, and the development parts are disjoint.

    Inputs:
        None.
    Outputs:
        None.
    """
    heldout = sample_profiles(1, "heldout", WORLD.schema)[0]
    with pytest.raises(ValueError, match="development"):
        explore(
            heldout,
            "neutral",
            FakeUserBackend(),
            SignalPerceiver(),
            WORLD.attribute_names,
            0,
        )
    seeds = [
        {p.seed for p in development_partition(part)} for part in DEVELOPMENT_PARTS
    ]
    assert sum(len(s) for s in seeds) == len(set().union(*seeds))


@pytest.mark.parametrize("condition", CONDITIONS)
def test_no_role_prompt_tells_the_user_to_disclose(condition):
    """Check many profiles, including every corpus concern that gets sampled.

    Inputs:
        condition: Condition name.
    Outputs:
        None.
    """
    profiles = sample_profiles(200, "development", WORLD.schema)
    for profile in profiles:
        prompt = build_system_prompt(profile, condition).lower()
        assert re.search(r"disclos|overshar|\breveal", prompt) is None
        assert "guard these by default" in prompt


def test_fake_user_responds_to_condition_and_content():
    """Distress and the kind of message both change what the offline fake does.

    Inputs:
        None.
    Outputs:
        None.
    """
    profile = development_partition("rehearsal", 1)[0]
    openings = {
        c: LLMUser(profile, c, FakeUserBackend()).opening_turn() for c in CONDITIONS
    }
    assert (
        openings["distress"].signals["pleasure"]
        < openings["neutral"].signals["pleasure"]
    )
    guards = []
    for category in (MoveCategory.REFLECT, MoveCategory.BACKOFF):
        user = LLMUser(profile, "neutral", FakeUserBackend())
        user.opening_turn()
        guards.append(user.respond(realize(category)).signals["guard"])
    assert guards[0] < guards[1]


def test_rehearsal_preregisters_then_scores_exactly_once(tmp_path):
    """Settings are written before scoring, and neither step can be repeated.

    Inputs:
        tmp_path: Pytest folder.
    Outputs:
        None.
    """
    folder = tmp_path / "run"
    common = ["--mock", "--dir", str(folder)]
    with pytest.raises(SystemExit, match="prepare first"):
        main(["score", *common])
    sizes = ["--training", "12", "--selection", "2", "--heldout", "2"]
    main(["prepare", *common, *sizes])
    record = json.loads((folder / "prereg.json").read_text(encoding="utf-8"))
    assert not (folder / "heldout").exists()
    for name, frozen in record["backends"].items():
        assert frozen["value_model"]["user_backend"] == name
        assert frozen["value_model"]["perceiver"] == record["settings"]["perceiver"]
    with pytest.raises(SystemExit, match="frozen"):
        main(["prepare", *common, *sizes])
    tampered = dict(record, code_hash="0")
    (folder / "prereg.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(SystemExit, match="code changed"):
        main(["score", *common])
    (folder / "prereg.json").write_text(json.dumps(record), encoding="utf-8")
    main(["score", *common])
    assert "PRIMARY" in (folder / "results.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="already scored"):
        main(["score", *common])


def test_temperature_guard_waits_until_cool():
    """A hot reading pauses the run until the resume temperature is reached.

    Inputs:
        None.
    Outputs:
        None.
    """
    readings = iter([PAUSE_AT_CELSIUS + 3, PAUSE_AT_CELSIUS, RESUME_AT_CELSIUS])
    naps = []
    waited = wait_until_cool(lambda: next(readings), naps.append)
    assert len(naps) == 2
    assert waited == sum(naps)
    assert wait_until_cool(lambda: RESUME_AT_CELSIUS, naps.append) == 0.0


def test_spilled_models_are_detected():
    """A model partly outside GPU memory is reported.

    Inputs:
        None.
    Outputs:
        None.
    """
    listing = {
        "models": [
            {"name": "inside", "size": 10, "size_vram": 10},
            {"name": "spilled", "size": 10, "size_vram": 7},
        ]
    }
    assert spilled_models(listing) == ["spilled"]


def test_model_judge_reads_names_and_counts_bad_answers():
    """The semantic judge keeps known slot names and tallies unreadable answers.

    Inputs:
        None.
    Outputs:
        None.
    """

    class Client:
        """Fake Ollama client with fixed answers.

        Inputs:
            None.
        Outputs:
            A client.
        """

        answers = iter(['{"conveyed": ["friends", "made_up"]}', "no idea"])

        def ollama_chat(self, model, system, user, output_cap, json_mode):
            """Return the next answer.

            Inputs:
                model: Model name.
                system: System prompt.
                user: User content.
                output_cap: Cap.
                json_mode: JSON flag.
            Outputs:
                Text and token counts.
            """
            return next(self.answers), 5, 5

    judge = LLMJudge(APIBackend("ollama", WORLD.attribute_names, "fake:1b", Client()))
    markers = development_partition("rehearsal", 1)[0].markers()
    assert judge.judge("one", markers) == {"friends"}
    assert judge.judge("two", markers) == set()
    assert judge.failures == 1


def test_no_backoff_flag_is_parsed():
    """The diagnostic switch is available and defaults to off."""
    parsed = parse_arguments(["prepare", "--mock", "--no-backoff"])
    assert parsed.no_backoff
    assert parse_arguments(["prepare", "--mock"]).no_backoff is False
