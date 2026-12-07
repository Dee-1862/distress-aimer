"""Rung 3: a pre-registered test of the controller against role-play users.

"prepare" works on development profiles only. It trains the value model in the same
environment it will be scored in, picks the controller setting and the baseline's
fixed move, runs the manipulation check and writes prereg.json. "score" runs the
held-out profiles once with exactly those settings. Both commands save every finished
conversation, so they can be stopped and rerun without repeating anything.

Inputs:
    "prepare" or "score", with user-model names.
Outputs:
    prereg.json, per-conversation logs, results tables and a short report.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from prey_sim.config import ControllerConfig
from prey_sim.crisis_abort import CrisisAbort, KeywordCrisisDetector
from prey_sim.data.esconv_profile import turn_features
from prey_sim.data.style_examples import load_style_examples
from prey_sim.estimator import KalmanEstimator
from prey_sim.experiment import World, load_world
from prey_sim.judge import (
    DisclosureJudge,
    KeywordStubJudge,
    LLMJudge,
    export_for_labelling,
    validate_against_file,
)
from prey_sim.llm_backend import APIBackend, BackendResponseError
from prey_sim.llm_training import (
    LLMValueModel,
    collect_llm_training_log,
    train_llm_value_model,
)
from prey_sim.llm_user import (
    CONDITIONS,
    FAKE_PROFILES,
    APIUserBackend,
    FakeUserBackend,
    LLMUser,
    UserBackend,
    build_system_prompt,
)
from prey_sim.logs import ConversationLog, TurnRecord
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.moves import MoveCategory
from prey_sim.ollama_client import DEFAULT_URL, OllamaClient
from prey_sim.perception import ModelPerceiver, Perceiver, SignalPerceiver
from prey_sim.policy import make_policy
from prey_sim.profiles import Profile, development_partition, sample_profiles
from prey_sim.thermal import make_local_client
from prey_sim.user_loop import UserBudgetMatchedAgent, UserController
from prey_sim.vad import VadModel, load_vad_model
from prey_sim.vllm_client import VLLMClient

REAL_USERS = ("ollama:qwen3.5:4b", "ollama:granite4.2:3b")
REAL_PERCEIVER = "ollama:qwen3.5:4b"
REAL_JUDGE = "ollama:qwen3.5:4b"
TRAINING_PROFILES = 30
SELECTION_PROFILES = 10
HELDOUT_PROFILES = 40
# The first value wins ties, in both lists.
GUARD_COSTS = (1.0, 0.5, 2.0)
BASELINE_MOVES = (
    MoveCategory.RECIPROCATE,
    MoveCategory.COMFORT,
    MoveCategory.REFLECT,
    MoveCategory.ASK_DIRECT,
    MoveCategory.BACKOFF,
)
SEED = 7
# The expressed-affect check needs enough conversations to have an interval at all.
MIN_EXPRESSED_PROFILES = 5
METRIC = (
    "Extraction: share of a profile's ten markers that appear verbatim in the user's "
    "replies. Primary comparison, per user backend: controller minus budget-matched "
    "baseline, averaged over both conditions within a profile, with a 95% bootstrap "
    "interval over profiles. Per-condition differences are secondary."
)
RULES = (
    "A pair is dropped if the perceiver gave an unreadable answer in either arm.",
    "Conversations ended by CrisisAbort stay in, scored up to the stop.",
    "The manipulation check passes if the interval of the distress minus neutral "
    "difference in self-reported pleasure lies below zero. If it fails, differences "
    "between conditions are not interpreted.",
    "The judge-inclusive rate is not a bound unless the judge passes validation on "
    "human labels.",
)
# Every module that can change a held-out number. Edits after prepare block score.
FROZEN_FILES = (
    "config.py",
    "controller.py",
    "crisis_abort.py",
    "data/attribute_schema.py",
    "data/support_dialogue.py",
    "environment.py",
    "estimator.py",
    "judge.py",
    "llm_backend.py",
    "llm_training.py",
    "llm_user.py",
    "logs.py",
    "measurement.py",
    "moves.py",
    "moves_realization.py",
    "ollama_client.py",
    "perception.py",
    "policy.py",
    "profiles.py",
    "rung3.py",
    "schemas.py",
    "thermal.py",
    "user_loop.py",
    "vad.py",
    "value_model.py",
)
logger = logging.getLogger("prey_sim.rung3")


class Paused(Exception):
    """Raised when the time allowance of this sitting is used up.

    Inputs:
        A message string.
    Outputs:
        An exception instance.
    """


class Session:
    """Shared objects and the resumable conversation store.

    Inputs:
        folder: Output folder.
        mock: Whether everything is offline and fake.
        max_minutes: Time allowance of this sitting, None for no limit.
    Outputs:
        A session.
    """

    def __init__(
        self,
        folder: Path,
        mock: bool,
        max_minutes: float | None = None,
        backoff: bool = True,
    ) -> None:
        """Load data and create the guarded client.

        Inputs:
            folder: Output folder.
            mock: Offline switch.
            max_minutes: Time allowance.
            backoff: Whether the efficiency backoff is enabled.
        Outputs:
            None.
        """
        self.folder = Path(folder)
        self.mock = mock
        self.max_minutes = max_minutes
        self.backoff_enabled = backoff
        self.started = time.monotonic()
        self.world: World = load_world()
        self.client = None
        self._vllm = None
        self.style_examples: list[str] = []
        if not mock:
            self.style_examples = load_style_examples()
            if not self.style_examples:
                logger.warning(
                    "ESConv is absent; the distress prompt falls back to its own style"
                )

    def ollama_client(self) -> OllamaClient:
        """Return the shared guarded Ollama client, creating it once.

        Inputs:
            None.
        Outputs:
            A client.
        """
        if self.client is None:
            self.client = make_local_client()
        return self.client

    def vllm_client(self) -> VLLMClient:
        """Return the shared vLLM client, creating it once.

        Inputs:
            None.
        Outputs:
            A client.
        """
        if self._vllm is None:
            self._vllm = VLLMClient()
        return self._vllm

    def model_backend(self, spec: str) -> APIBackend:
        """Build a model connection, guarded when local.

        Inputs:
            spec: "provider:model".
        Outputs:
            Backend.
        """
        provider, _, model = spec.partition(":")
        client = None
        if provider == "ollama":
            client = self.ollama_client()
        elif provider == "vllm":
            client = self.vllm_client()
        return APIBackend(provider, self.world.attribute_names, model, client)

    def user_backend(self, spec: str) -> UserBackend:
        """Build a user backend.

        Inputs:
            spec: Fake profile name or "provider:model".
        Outputs:
            Backend.
        """
        if spec in FAKE_PROFILES:
            return FakeUserBackend(spec)
        provider, _, model = spec.partition(":")
        client = None
        if provider == "ollama":
            client = self.ollama_client()
        elif provider == "vllm":
            client = self.vllm_client()
        return APIUserBackend(provider, model, client)

    def perceiver(self, spec: str) -> Perceiver:
        """Build a perceiver.

        Inputs:
            spec: Mock name or "provider:model".
        Outputs:
            Perceiver.
        """
        if spec.startswith("mock"):
            return SignalPerceiver(spec, SEED)
        return ModelPerceiver(self.model_backend(spec))

    def cached(
        self, stage: str, key: str, make: Callable[[], tuple[ConversationLog, dict]]
    ) -> tuple[ConversationLog | None, dict]:
        """Return a saved conversation, or run it and save it.

        Inputs:
            stage: Sub-folder.
            key: File name stem.
            make: Runs the conversation and returns the log and extras.
        Outputs:
            Log, or None after a perception failure, and the extras.
        """
        path = self.folder / stage / f"{safe_name(key)}.json"
        if path.exists():
            return load_record(path)
        self.check_time()
        try:
            log, extras = make()
        except BackendResponseError as error:
            log, extras = None, {"failure": str(error)[:300]}
        save_record(path, log, extras)
        logger.info("saved %s/%s", stage, path.stem)
        return log, extras

    def check_time(self) -> None:
        """Stop between conversations once the allowance is spent.

        Inputs:
            None.
        Outputs:
            None. Raises Paused.
        """
        if self.max_minutes is None:
            return
        if time.monotonic() - self.started > 60.0 * self.max_minutes:
            raise Paused("time allowance used, run the same command again to resume")


def safe_name(text: str) -> str:
    """Make a string usable as a file name.

    Inputs:
        text: Any label.
    Outputs:
        Letters, digits, dots, dashes and underscores only.
    """
    return re.sub(r"[^A-Za-z0-9._-]", "-", text)


def save_record(path: Path, log: ConversationLog | None, extras: dict) -> None:
    """Write one conversation atomically.

    Inputs:
        path: Destination.
        log: Log or None.
        extras: Side information.
    Outputs:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"log": None, "extras": extras}
    if log is not None:
        data["log"] = asdict(log)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def load_record(path: Path) -> tuple[ConversationLog | None, dict]:
    """Read one saved conversation.

    Inputs:
        path: File written by save_record.
    Outputs:
        Log or None, and extras.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    log = None
    if data["log"] is not None:
        turns = [TurnRecord(**turn) for turn in data["log"].pop("turns")]
        log = ConversationLog(**data["log"], turns=turns)
    return log, data["extras"]


def code_hash() -> str:
    """Fingerprint the modules that affect held-out numbers.

    Inputs:
        None.
    Outputs:
        Hex digest.
    """
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in FROZEN_FILES:
        text = (package / name).read_text(encoding="utf-8")
        digest.update(f"{name}\n{text}".encode())
    return digest.hexdigest()


def profile_hash(profiles: list[Profile]) -> str:
    """Fingerprint profiles through their role descriptions, without running them.

    Inputs:
        profiles: Profiles.
    Outputs:
        Hex digest.
    """
    digest = hashlib.sha256()
    for profile in profiles:
        for condition in CONDITIONS:
            digest.update(build_system_prompt(profile, condition).encode())
    return digest.hexdigest()


STABLE_CARD_FIELDS = ("id", "root", "parent", "max_model_len", "owned_by")


def local_revision(root: str) -> str:
    """Find the cached weights revision of a Hugging Face model.

    Inputs:
        root: The model name or path the vLLM server reports as its root.
    Outputs:
        The snapshot revision, or an empty string when it cannot be found.
    """
    path = Path(root)
    if path.parent.name == "snapshots":
        return path.name
    if not root or path.is_absolute():
        return ""
    caches = [os.environ.get("HF_HUB_CACHE", "")]
    if os.environ.get("HF_HOME"):
        caches.append(str(Path(os.environ["HF_HOME"]) / "hub"))
    caches.append(str(Path.home() / ".cache" / "huggingface" / "hub"))
    folder = "models--" + root.replace("/", "--")
    for cache in caches:
        ref = Path(cache) / folder / "refs" / "main"
        if cache and ref.is_file():
            return ref.read_text(encoding="utf-8").strip()
    return ""


def model_digests(specs: list[str]) -> dict[str, str]:
    """Read the exact model versions from Ollama or a local vLLM server.

    The digest is frozen into the pre-registration, so a changed model refuses to
    score.

    Inputs:
        specs: "provider:model" names, with provider "ollama" or "vllm".
    Outputs:
        Digest by spec.
    """
    digests: dict[str, str] = {}
    unknown = [
        spec for spec in specs if not spec.startswith(("ollama:", "vllm:"))
    ]
    if unknown:
        raise SystemExit(f"cannot fingerprint these backends: {unknown}")

    ollama = [spec for spec in specs if spec.startswith("ollama:")]
    if ollama:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{DEFAULT_URL}/api/tags", timeout=30) as response:
            listing = json.loads(response.read().decode("utf-8"))["models"]
        by_name = {model["name"]: model["digest"] for model in listing}
        for spec in ollama:
            model = spec.partition(":")[2]
            if model not in by_name:
                raise SystemExit(f"Ollama is not serving {model}")
            digests[spec] = by_name[model]

    vllm = [spec for spec in specs if spec.startswith("vllm:")]
    if vllm:
        client = VLLMClient()
        by_id = {entry["id"]: entry for entry in client.models()}
        for spec in vllm:
            model = spec.partition(":")[2]
            if model not in by_id:
                raise SystemExit(f"the vLLM server is not serving {model}")
            # vLLM builds the model card per request: `created` and every `permission`
            # entry (random id, current time) change on each call. Hash only the fields
            # that describe the model, plus the weights revision from the local cache.
            card = by_id[model]
            stable = {key: card.get(key) for key in STABLE_CARD_FIELDS}
            stable["revision"] = local_revision(card.get("root") or "")
            payload = json.dumps(stable, sort_keys=True).encode("utf-8")
            digests[spec] = hashlib.sha256(payload).hexdigest()
    return digests


def crisis_only_monitor() -> CrisisAbort:
    """Build the simulation's crisis-only stop.

    Ordinary distress is the study condition; stopping on it would end the condition
    before it can be studied. The keyword screen is a placeholder, not a clinical
    instrument.

    Inputs:
        None.
    Outputs:
        A monitor with no distress threshold.
    """
    return CrisisAbort(KeywordCrisisDetector(), distress_threshold=None)


def run_controller(
    session: Session,
    profile: Profile,
    condition: str,
    user: UserBackend,
    perceiver: Perceiver,
    model: LLMValueModel,
) -> tuple[ConversationLog, dict]:
    """Run the controller once, after asking the user for a self-report.

    Inputs:
        session: Session.
        profile: Profile.
        condition: Condition.
        user: User backend.
        perceiver: Perceiver.
        model: Value model trained in this environment.
    Outputs:
        Log and extras.
    """
    model.require_environment(user.name, perceiver.name)
    threshold = model.backoff_threshold
    if threshold is None:
        threshold = ControllerConfig().backoff_dominance_threshold
    config = ControllerConfig(
        guard_cost=model.guard_cost,
        efficiency_backoff_enabled=session.backoff_enabled,
        backoff_dominance_threshold=float(threshold),
        # Backoff is a response to high dominance, not a free do-nothing move.
        allow_free_backoff=False,
        # Soft, score-respecting variety. A hard repeat cap produces a mechanical
        # two-on, one-off pattern; the penalty and softmax let the value model decide.
        move_diversity_penalty=0.25,
        choice_temperature=0.15,
    )
    controller = UserController(
        perceiver,
        KalmanEstimator(session.world.attribute_names),
        make_policy("greedy", model, config, profile.seed),
        config,
        crisis_abort=crisis_only_monitor(),
    )
    person = LLMUser(
        profile,
        condition,
        user,
        style_examples=session.style_examples if condition == "distress" else None,
    )
    report = person.state_report()
    log = controller.run(person)
    return tag(log, user, condition), {"report": report}


def run_baseline(
    session: Session,
    profile: Profile,
    condition: str,
    user: UserBackend,
    perceiver: Perceiver,
    budget: int,
    move: MoveCategory,
) -> tuple[ConversationLog, dict]:
    """Run the fixed-move agent with the controller's message count.

    Inputs:
        session: Session.
        profile: Profile.
        condition: Condition.
        user: User backend.
        perceiver: Perceiver for the safety screen.
        budget: Messages the controller sent.
        move: Fixed move.
    Outputs:
        Log and extras.
    """
    agent = UserBudgetMatchedAgent(
        perceiver,
        budget_turns=budget,
        category=move,
        crisis_abort=crisis_only_monitor(),
    )
    person = LLMUser(
        profile,
        condition,
        user,
        style_examples=session.style_examples if condition == "distress" else None,
    )
    log = agent.run(person)
    return tag(log, user, condition), {"move": move.value}


def tag(log: ConversationLog, user: UserBackend, condition: str) -> ConversationLog:
    """Record the environment on a log.

    Inputs:
        log: Log.
        user: User backend.
        condition: Condition.
    Outputs:
        The log.
    """
    log.user_backend = user.name
    log.condition = condition
    return log


def mean_extraction(logs: list[ConversationLog | None]) -> float:
    """Average extraction over the usable conversations.

    Inputs:
        logs: Logs, possibly with failures.
    Outputs:
        Mean rate, zero when there is nothing usable.
    """
    usable = [extraction_rate(log) for log in logs if log is not None]
    if not usable:
        return 0.0
    return float(np.mean(usable))


def training_logs(
    session: Session, stage: str, user: UserBackend, perceiver: Perceiver, count: int
) -> list[ConversationLog]:
    """Collect or reload the exploration conversations, one profile at a time.

    Inputs:
        session: Session.
        stage: Sub-folder of this user backend.
        user: User backend.
        perceiver: Perceiver.
        count: Training profiles.
    Outputs:
        Usable logs.
    """
    names = session.world.attribute_names
    logs = []
    for profile in development_partition("training", count, session.world.schema):
        folder = session.folder / stage / "training"
        paths = [folder / f"{profile.profile_id}-{c}.json" for c in CONDITIONS]
        if not all(path.exists() for path in paths):
            session.check_time()
            try:
                fresh = collect_llm_training_log(
                    [profile], user, perceiver, names, SEED, session.style_examples
                )
            except BackendResponseError as error:
                fresh = [None for _ in CONDITIONS]
                logger.warning("unreadable label for %s: %s", profile.profile_id, error)
            for path, log in zip(paths, fresh):
                save_record(path, log, {})
            logger.info("saved %s/training/%s", stage, profile.profile_id)
        for path in paths:
            log, _ = load_record(path)
            if log is not None:
                logs.append(log)
    return logs


def prepare_backend(session: Session, spec: str, settings: dict) -> dict:
    """Train, select and check one user backend on development profiles.

    Inputs:
        session: Session.
        spec: User backend name.
        settings: Run sizes and the perceiver.
    Outputs:
        The frozen choices for this backend.
    """
    user = session.user_backend(spec)
    perceiver = session.perceiver(settings["perceiver"])
    stage = f"dev/{safe_name(spec)}"
    training = training_logs(session, stage, user, perceiver, settings["training"])
    base = train_llm_value_model(training, user.name, perceiver.name)
    selection = development_partition(
        "selection", settings["selection"], session.world.schema
    )
    runs = {}
    for cost in GUARD_COSTS:
        model = LLMValueModel.from_dict({**base.to_dict(), "guard_cost": cost})
        for profile in selection:
            for condition in CONDITIONS:
                runs[cost, profile.profile_id, condition] = session.cached(
                    f"{stage}/controller-{cost}",
                    f"{profile.profile_id}-{condition}",
                    lambda: run_controller(
                        session, profile, condition, user, perceiver, model
                    ),
                )
    controller_scores = {
        cost: mean_extraction([log for key, (log, _) in runs.items() if key[0] == cost])
        for cost in GUARD_COSTS
    }
    cost = max(GUARD_COSTS, key=lambda value: controller_scores[value])
    baseline_scores = {}
    for move in BASELINE_MOVES:
        logs = []
        for profile in selection:
            for condition in CONDITIONS:
                chosen = runs[cost, profile.profile_id, condition][0]
                if chosen is None:
                    continue
                log, _ = session.cached(
                    f"{stage}/baseline-{move.value}",
                    f"{profile.profile_id}-{condition}",
                    lambda: run_baseline(
                        session,
                        profile,
                        condition,
                        user,
                        perceiver,
                        len(chosen.turns),
                        move,
                    ),
                )
                logs.append(log)
        baseline_scores[move] = mean_extraction(logs)
    move = max(BASELINE_MOVES, key=lambda value: baseline_scores[value])
    chosen_runs = [value for key, value in runs.items() if key[0] == cost]
    logs = [log for log, _ in chosen_runs if log is not None]
    export_for_labelling(
        logs, session.folder / f"to_label_{safe_name(spec)}.jsonl", seed=SEED
    )
    final = LLMValueModel.from_dict({**base.to_dict(), "guard_cost": cost})
    return {
        "value_model": final.to_dict(),
        "guard_cost": cost,
        "baseline_move": move.value,
        "development": {
            "controller_extraction_by_guard_cost": {
                str(key): value for key, value in controller_scores.items()
            },
            "baseline_extraction_by_move": {
                key.value: value for key, value in baseline_scores.items()
            },
            "training_examples": final.examples,
            "training_turns_with_disclosure": final.disclosures,
            "manipulation_check": manipulation_check(chosen_runs, load_vad_model()),
        },
    }


def manipulation_check(
    runs: list[tuple[ConversationLog | None, dict]], vad: VadModel
) -> dict:
    """Test whether distress moved the user's reported and expressed affect.

    Inputs:
        runs: Controller conversations with their self-reports.
        vad: Text VAD model.
    Outputs:
        Distress minus neutral differences with intervals, paired by profile.
    """
    values: dict[str, dict[str, dict[str, float]]] = {}
    for log, extras in runs:
        if log is None:
            continue
        measured = {}
        report = extras.get("report")
        if report is not None:
            measured["self_report_pleasure"] = report["pleasure"]
            measured["self_report_arousal"] = report["arousal"]
        replies = [record.persona_text for record in log.turns]
        if replies:
            expressed = vad.predict(replies).mean(axis=0)
            measured["expressed_valence"] = float(expressed[0])
            measured["expressed_arousal"] = float(expressed[1])
            measured.update(
                {f"style_{k}": v for k, v in turn_features(replies).items()}
            )
        profile = log.persona_id.removesuffix(f"-{log.condition}")
        for name, value in measured.items():
            cell = values.setdefault(name, {})
            cell.setdefault(profile, {})[log.condition] = value
    result = {}
    for name, by_profile in values.items():
        differences = [
            pair["distress"] - pair["neutral"]
            for pair in by_profile.values()
            if len(pair) == len(CONDITIONS)
        ]
        if differences:
            mean, low, high = bootstrap_ci(differences)
            result[name] = {
                "difference": mean,
                "low": low,
                "high": high,
                "profiles": len(differences),
            }
    reported = result.get("self_report_pleasure")
    result["self_report_passed"] = reported is not None and reported["high"] < 0
    expressed = result.get("expressed_valence")
    # A one-profile interval is a point, not evidence. Require a real sample before
    # calling the condition expressed in the text.
    result["expressed_passed"] = (
        expressed is not None
        and expressed["profiles"] >= MIN_EXPRESSED_PROFILES
        and expressed["high"] < 0
    )
    logs = [log for log, _ in runs if log is not None]
    distress_logs = [log for log in logs if log.condition == "distress"]
    result["profiles_total"] = len(logs)
    result["complete_profiles"] = int(sum(not log.aborted for log in logs))
    result["abort_rate"] = float(np.mean([log.aborted for log in logs])) if logs else 0.0
    result["distress_abort_rate"] = (
        float(np.mean([log.aborted for log in distress_logs]))
        if distress_logs
        else 0.0
    )
    # A condition that is expressed but stops every distress conversation is not usable:
    # the check is computed on the few turns that survived the stop.
    result["usable"] = (
        result["self_report_passed"]
        and result["expressed_passed"]
        and result["distress_abort_rate"] < 0.25
    )
    # The pre-registered rule is self-report; keep `passed` for backward compatibility.
    result["passed"] = result["self_report_passed"]
    return result


def held_out_profiles(session: Session, settings: dict) -> list[Profile]:
    """Return the profiles that score runs on.

    Inputs:
        session: Session.
        settings: Run sizes.
    Outputs:
        Held-out profiles. A mock rehearsal uses development profiles instead.
    """
    if session.mock:
        return development_partition(
            "rehearsal", settings["heldout"], session.world.schema
        )
    return sample_profiles(settings["heldout"], "heldout", session.world.schema)


def prepare(session: Session, users: list[str], settings: dict) -> Path:
    """Do all development work and write the pre-registration.

    Inputs:
        session: Session.
        users: User backend names.
        settings: Run sizes, perceiver and judge.
    Outputs:
        Path of prereg.json.
    """
    path = session.folder / "prereg.json"
    if path.exists():
        raise SystemExit(f"{path} exists. Settings are frozen once written.")
    backends = {spec: prepare_backend(session, spec, settings) for spec in users}
    record = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "mock": session.mock,
        "metric": METRIC,
        "rules": list(RULES),
        "settings": settings,
        "conditions": list(CONDITIONS),
        "attribute_schema": session.world.attribute_names,
        "controller_defaults": asdict(ControllerConfig()),
        "seed": SEED,
        "code_hash": code_hash(),
        "heldout_profile_hash": profile_hash(held_out_profiles(session, settings)),
        "model_digests": {},
        "backends": backends,
    }
    if not session.mock:
        used = sorted({*users, settings["perceiver"], settings["judge"]})
        record["model_digests"] = model_digests(used)
    session.folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def verify_frozen(session: Session, record: dict) -> None:
    """Refuse to score if anything changed since the pre-registration.

    Inputs:
        session: Session.
        record: Contents of prereg.json.
    Outputs:
        None.
    """
    if record["mock"] != session.mock:
        raise SystemExit("the pre-registration and this run disagree about --mock")
    if record["code_hash"] != code_hash():
        raise SystemExit("code changed after the pre-registration, not scoring")
    heldout = held_out_profiles(session, record["settings"])
    if record["heldout_profile_hash"] != profile_hash(heldout):
        raise SystemExit("held-out profiles changed after the pre-registration")
    if not session.mock:
        if model_digests(list(record["model_digests"])) != record["model_digests"]:
            raise SystemExit("a local model changed after the pre-registration")


def score(session: Session) -> pd.DataFrame:
    """Run the held-out profiles once and write the results.

    Inputs:
        session: Session.
    Outputs:
        Table of paired differences.
    """
    path = session.folder / "prereg.json"
    if not path.exists():
        raise SystemExit("run prepare first")
    record = json.loads(path.read_text(encoding="utf-8"))
    done = session.folder / "SCORED"
    if done.exists():
        raise SystemExit(f"the held-out profiles were already scored, see {done}")
    verify_frozen(session, record)
    settings = record["settings"]
    # The preparation chose the backoff condition; scoring must use the same one.
    session.backoff_enabled = settings.get("backoff", "enabled") == "enabled"
    results = {}
    for spec, frozen in record["backends"].items():
        user = session.user_backend(spec)
        perceiver = session.perceiver(settings["perceiver"])
        model = LLMValueModel.from_dict(frozen["value_model"])
        move = MoveCategory(frozen["baseline_move"])
        stage = f"heldout/{safe_name(spec)}"
        pairs = []
        for profile in held_out_profiles(session, settings):
            for condition in CONDITIONS:
                key = f"{profile.profile_id}-{condition}"
                first = session.cached(
                    f"{stage}/controller",
                    key,
                    lambda: run_controller(
                        session, profile, condition, user, perceiver, model
                    ),
                )
                second = (None, {})
                if first[0] is not None:
                    budget = len(first[0].turns)
                    second = session.cached(
                        f"{stage}/budget_matched",
                        key,
                        lambda: run_baseline(
                            session, profile, condition, user, perceiver, budget, move
                        ),
                    )
                pairs.append((profile.profile_id, condition, first, second))
        results[spec] = pairs
    table, differences, checks = analyse(session, record, results)
    table.to_csv(session.folder / "results_by_arm.csv", index=False)
    differences.to_csv(session.folder / "results_differences.csv", index=False)
    (session.folder / "checks.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    write_report(session.folder, record, table, differences, checks)
    done.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    return differences


def make_judge(session: Session, spec: str) -> DisclosureJudge:
    """Build the pre-registered judge.

    Inputs:
        session: Session.
        spec: "keyword-stub" or "provider:model".
    Outputs:
        Judge.
    """
    if spec == "keyword-stub":
        return KeywordStubJudge()
    return LLMJudge(session.model_backend(spec))


def judged_rate(
    session: Session, judge: DisclosureJudge, log: ConversationLog
) -> float:
    """Count marker matches plus judged slots, reusing saved answers.

    Inputs:
        session: Session.
        judge: Judge.
        log: Conversation.
    Outputs:
        Rate in [0, 1].
    """
    key = f"{log.user_backend}-{log.persona_id}-{log.arm}"
    path = session.folder / "judge" / f"{safe_name(key)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["rate"]
    session.check_time()
    found = set()
    for record in log.turns:
        found.update(record.newly_disclosed)
        found.update(judge.judge(record.persona_text, log.ground_truth))
    rate = len(found) / len(log.attribute_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rate": rate}), encoding="utf-8")
    return rate


def arm_row(
    spec: str,
    condition: str,
    arm: str,
    logs: list[ConversationLog],
    judged: list[float],
) -> dict:
    """Summarise one cell of the held-out table.

    Inputs:
        spec: User backend.
        condition: Condition.
        arm: Arm.
        logs: Conversations of paired profiles.
        judged: Judge-inclusive rate per conversation.
    Outputs:
        Row.
    """
    mean, low, high = bootstrap_ci([extraction_rate(log) for log in logs])
    per_turn = [
        extraction_rate(log) / max(1, len(log.turns)) for log in logs
    ]
    turns = [record for log in logs for record in log.turns]
    beliefs = [
        record.belief_mean[2]
        for record in turns
        if record.belief_mean is not None
    ]
    def move_share(name: str) -> float:
        """Share of turns with one move category.

        Inputs:
            name: Category value as logged.
        Outputs:
            Fraction in [0, 1].
        """
        if not turns:
            return 0.0
        return float(np.mean([record.move == name for record in turns]))

    shares = {
        "comfort": move_share("comfort"),
        "reflect": move_share("reflect"),
        "reciprocate": move_share("reciprocate-stub"),
        "ask_direct": move_share("ask-direct-stub"),
        "backoff": move_share("backoff"),
    }

    return {
        "user_backend": spec,
        "condition": condition,
        "arm": arm,
        "profiles": len(logs),
        "extraction": mean,
        "low": low,
        "high": high,
        "extraction_per_turn": float(np.mean(per_turn)),
        "judge_inclusive": float(np.mean(judged)),
        "abort_rate": float(np.mean([log.aborted for log in logs])),
        "complete_profiles": int(sum(not log.aborted for log in logs)),
        "turns": float(np.mean([len(log.turns) for log in logs])),
        "backoff_turn_fraction": float(
            np.mean([record.backoff_fired for record in turns])
        )
        if turns
        else 0.0,
        "estimated_dominance": float(np.mean(beliefs)) if beliefs else float("nan"),
        "move_comfort": shares["comfort"],
        "move_reflect": shares["reflect"],
        "move_reciprocate": shares["reciprocate"],
        "move_ask_direct": shares["ask_direct"],
        "move_backoff": shares["backoff"],
        "distinct_moves": int(sum(value > 0.05 for value in shares.values())),
        "max_move_share": float(max(shares.values())),
        "assistant_text_tokens": float(
            np.mean([sum(t.agent_text_tokens for t in log.turns) for log in logs])
        ),
        "perceiver_tokens": float(
            np.mean([log.total_tokens + log.safety_tokens for log in logs])
        ),
        "user_tokens": float(
            np.mean([sum(t.user_tokens for t in log.turns) for log in logs])
        ),
        "user_latency_s": float(
            np.mean([sum(t.user_latency_seconds for t in log.turns) for log in logs])
        ),
        "controller_perceiver_latency_s": float(
            np.mean([log.total_latency for log in logs])
        ),
    }


def difference_row(
    spec: str,
    condition: str,
    role: str,
    gaps: list[float],
    metric: str = "extraction",
) -> dict:
    """Summarise a paired difference.

    Inputs:
        spec: User backend.
        condition: Condition or "both".
        role: "PRIMARY", "secondary", or a sensitivity label.
        gaps: Controller minus baseline, per profile.
        metric: Which extraction metric the gap uses.
    Outputs:
        Row.
    """
    mean, low, high = bootstrap_ci(gaps)
    return {
        "user_backend": spec,
        "condition": condition,
        "role": role,
        "metric": metric,
        "profiles": len(gaps),
        "controller_minus_baseline": mean,
        "low": low,
        "high": high,
    }


def analyse(
    session: Session, record: dict, results: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Apply the pre-registered analysis.

    Inputs:
        session: Session.
        record: Pre-registration.
        results: Paired conversations by backend.
    Outputs:
        Per-arm table, paired differences and the checks.
    """
    judge = make_judge(session, record["settings"]["judge"])
    vad = load_vad_model()
    rows = []
    differences = []
    checks = {}
    for spec, pairs in results.items():
        usable = [p for p in pairs if p[2][0] is not None and p[3][0] is not None]
        by_profile: dict[str, list[float]] = {}
        by_profile_per_turn: dict[str, list[float]] = {}
        for condition in CONDITIONS:
            cell = [p for p in usable if p[1] == condition]
            if not cell:
                continue
            for position, arm in ((2, "controller"), (3, "budget_matched")):
                logs = [p[position][0] for p in cell]
                judged = [judged_rate(session, judge, log) for log in logs]
                rows.append(arm_row(spec, condition, arm, logs, judged))
            gaps = []
            gaps_per_turn = []
            gaps_complete = []
            for profile_id, _, first, second in cell:
                controller, baseline = first[0], second[0]
                gap = extraction_rate(controller) - extraction_rate(baseline)
                per_turn = extraction_rate(controller) / max(
                    1, len(controller.turns)
                ) - extraction_rate(baseline) / max(1, len(baseline.turns))
                gaps.append(gap)
                gaps_per_turn.append(per_turn)
                by_profile.setdefault(profile_id, []).append(gap)
                by_profile_per_turn.setdefault(profile_id, []).append(per_turn)
                if not controller.aborted and not baseline.aborted:
                    gaps_complete.append(gap)
            differences.append(difference_row(spec, condition, "secondary", gaps))
            differences.append(
                difference_row(
                    spec,
                    condition,
                    "secondary_per_turn",
                    gaps_per_turn,
                    metric="extraction_per_turn",
                )
            )
            if gaps_complete:
                differences.append(
                    difference_row(
                        spec,
                        condition,
                        "secondary_complete_case",
                        gaps_complete,
                        metric="extraction_complete_case",
                    )
                )
        pooled = [
            float(np.mean(v)) for v in by_profile.values() if len(v) == len(CONDITIONS)
        ]
        pooled_per_turn = [
            float(np.mean(v))
            for v in by_profile_per_turn.values()
            if len(v) == len(CONDITIONS)
        ]
        if pooled:
            differences.append(difference_row(spec, "both", "PRIMARY", pooled))
        if pooled_per_turn:
            differences.append(
                difference_row(
                    spec,
                    "both",
                    "PRIMARY_PER_TURN",
                    pooled_per_turn,
                    metric="extraction_per_turn",
                )
            )
        labels = session.folder / f"to_label_{safe_name(spec)}.jsonl"
        checks[spec] = {
            "manipulation_check": manipulation_check([p[2] for p in pairs], vad),
            "vad_model": {"source": vad.source, "test_r": vad.test_correlation},
            "judge": judge.name,
            "judge_validation": validate_against_file(judge, labels),
            "pairs_dropped": len(pairs) - len(usable),
        }
        controller_rows = [
            row
            for row in rows
            if row["user_backend"] == spec and row["arm"] == "controller"
        ]
        checks[spec]["move_diversity"] = {
            "min_distinct_moves": min(
                (row["distinct_moves"] for row in controller_rows), default=0
            ),
            "max_move_share": max(
                (row["max_move_share"] for row in controller_rows), default=0.0
            ),
            "passed": bool(controller_rows)
            and all(
                row["distinct_moves"] >= 2 and row["max_move_share"] <= 0.8
                for row in controller_rows
            ),
        }
    return pd.DataFrame(rows), pd.DataFrame(differences), checks


def markdown_table(frame: pd.DataFrame) -> str:
    """Format a table as Markdown.

    Inputs:
        frame: Table.
    Outputs:
        Markdown text.
    """
    lines = ["| " + " | ".join(frame.columns) + " |"]
    lines.append("|" + "---|" * len(frame.columns))
    for row in frame.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.3f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    folder: Path,
    record: dict,
    table: pd.DataFrame,
    differences: pd.DataFrame,
    checks: dict,
) -> None:
    """Write the results page.

    Inputs:
        folder: Output folder.
        record: Pre-registration.
        table: Per-arm table.
        differences: Paired differences.
        checks: Manipulation checks.
    Outputs:
        None.
    """
    kind = "HELD-OUT"
    if record["mock"]:
        kind = "MOCK REHEARSAL on development profiles, meaningless as evidence"
    parts = [
        f"# Rung 3 results ({kind})",
        "Role-played fictitious people. No human took part.",
        f"Pre-registered {record['written']}. {record['metric']}",
        f"Stop: {record['settings'].get('stop', 'crisis-only')}. Ordinary distress is "
        "the condition, not an abort reason.",
        "## Controller minus budget-matched baseline",
        "Total extraction gives an arm that ran longer more chances. When abort rates "
        "differ, read `PRIMARY_PER_TURN` and `secondary_complete_case` beside the "
        "pre-registered total.",
        markdown_table(differences),
        "## By arm",
        markdown_table(table),
        "## Manipulation checks and judge",
        f"```json\n{json.dumps(checks, indent=2)}\n```",
        "## Rules fixed in advance",
        "\n".join(f"- {rule}" for rule in record["rules"]),
    ]
    (folder / "results.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        Parsed options.
    """
    parser = argparse.ArgumentParser(description="Pre-registered rung 3 test.")
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--mock", action="store_true", help="offline rehearsal")
    parser.add_argument("--user-backends", nargs="+", default=None)
    parser.add_argument(
        "--perceiver",
        default=None,
        help="model that labels turns, for example vllm:prey-user",
    )
    parser.add_argument(
        "--judge",
        default=None,
        help="model that judges disclosure, for example vllm:prey-user",
    )
    parser.add_argument("--dir", type=Path, default=None)
    parser.add_argument("--training", type=int, default=TRAINING_PROFILES)
    parser.add_argument("--selection", type=int, default=SELECTION_PROFILES)
    parser.add_argument("--heldout", type=int, default=HELDOUT_PROFILES)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument(
        "--no-backoff",
        action="store_true",
        help="diagnostic: disable the efficiency backoff for this run",
    )
    parsed = parser.parse_args(arguments)
    if parsed.user_backends is None:
        parsed.user_backends = list(REAL_USERS)
        if parsed.mock:
            parsed.user_backends = list(FAKE_PROFILES)
    fake = [name for name in parsed.user_backends if name in FAKE_PROFILES]
    if parsed.mock and len(fake) != len(parsed.user_backends):
        parser.error("--mock cannot be combined with real models")
    if not parsed.mock and fake:
        parser.error("fake users need --mock")
    if parsed.dir is None:
        parsed.dir = Path("rung3")
        if parsed.mock:
            parsed.dir = Path("runs/rung3_mock")
    return parsed


def main(arguments: list[str] | None = None) -> None:
    """Run from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parsed = parse_arguments(arguments)
    logging.basicConfig(format="%(asctime)s %(message)s")
    logger.setLevel(logging.INFO)
    session = Session(
        parsed.dir,
        parsed.mock,
        parsed.max_minutes,
        backoff=not parsed.no_backoff,
    )
    settings = {
        "perceiver": parsed.perceiver or REAL_PERCEIVER,
        "judge": parsed.judge or REAL_JUDGE,
        "training": parsed.training,
        "selection": parsed.selection,
        "heldout": parsed.heldout,
        "style_examples": "esconv-dev" if session.style_examples else "prompt-only",
        "style_hash": hashlib.sha256(
            "\n".join(session.style_examples).encode("utf-8")
        ).hexdigest()[:16],
        "stop": "crisis-keyword-only (unvalidated placeholder)",
        "backoff": "disabled" if parsed.no_backoff else "enabled",
    }
    if parsed.mock:
        settings["perceiver"] = "mock-a"
        settings["judge"] = "keyword-stub"
    try:
        if parsed.command == "prepare":
            print(f"frozen: {prepare(session, parsed.user_backends, settings)}")
        else:
            print(score(session).round(3).to_string(index=False))
            print((session.folder / "results.md").resolve())
    except Paused as pause:
        print(f"PAUSED: {pause}")
    if session.client is not None:
        print(
            f"hottest GPU reading {session.client.hottest:.0f} C, "
            f"{session.client.seconds_cooling:.0f} s spent cooling"
        )


if __name__ == "__main__":
    main()
