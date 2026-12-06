"""The 2x2 experiment, the ablation arms and a command-line runner.

Inputs:
    An experiment configuration.
Outputs:
    Conversation logs, written as JSONL when run from the command line.
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from prey_sim.baselines import BudgetMatchedSingleAgent, StaticSingleAgent
from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.controller import Controller, collect_training_log
from prey_sim.crisis_abort import DISTRESS_STOP_THRESHOLD, CrisisAbort
from prey_sim.data.action_vocabulary import load_action_vocabulary
from prey_sim.data.attribute_schema import AttributeSchema, load_attribute_schema
from prey_sim.data.persona_calibration import (
    PersonaCalibration,
    load_persona_calibration,
)
from prey_sim.estimator import KalmanEstimator
from prey_sim.llm_backend import MOCK_PROFILES, APIBackend, LLMBackend, MockBackend
from prey_sim.logs import ConversationLog, write_jsonl
from prey_sim.moves import ALL_MOVES, MoveCategory, get_move
from prey_sim.persona import (
    PersonaDynamics,
    PersonaSpec,
    SimulatedPersona,
    generate_persona_specs,
)
from prey_sim.policy import make_policy
from prey_sim.value_model import ValueModel

DEFAULT_RUN_DIR = Path("runs/latest")
logger = logging.getLogger("prey_sim.experiment")


@dataclass
class ExperimentResult:
    """Logs of a run with its metadata.

    Inputs:
        logs: Conversation logs.
        meta: Settings and data provenance.
    Outputs:
        A result.
    """

    logs: list[ConversationLog]
    meta: dict

    def select(
        self, arm: str, backend: str | None = None, shift: float = 0.0
    ) -> list[ConversationLog]:
        """Filter conversations by cell.

        Inputs:
            arm: Arm name.
            backend: Backend name, or None for all.
            shift: Framing shift.
        Outputs:
            Matching logs.
        """
        chosen = []
        for log in self.logs:
            if log.arm != arm or log.framing_shift != shift:
                continue
            if backend is not None and log.backend != backend:
                continue
            chosen.append(log)
        return chosen


@dataclass
class World:
    """Loaded data shared by every cell.

    Inputs:
        schema: Attribute schema.
        calibration: Disclosure calibration.
    Outputs:
        A world.
    """

    schema: AttributeSchema
    calibration: PersonaCalibration
    dynamics: PersonaDynamics | None = None

    def persona(
        self, spec: PersonaSpec, shift: float = 0.0, sensitivity: float = 1.0
    ) -> SimulatedPersona:
        """Create a fresh persona.

        Inputs:
            spec: Starting conditions.
            shift: Assumed framing shift.
            sensitivity: Backend multiplier on the shift.
        Outputs:
            A new persona.
        """
        return SimulatedPersona(
            spec,
            self.schema.attributes,
            self.calibration,
            dynamics=self.dynamics,
            framing_shift=shift,
            framing_sensitivity=sensitivity,
        )

    @property
    def attribute_names(self) -> list[str]:
        """Return the slot names.

        Inputs:
            None.
        Outputs:
            Attribute names in order.
        """
        return [attribute.name for attribute in self.schema.attributes]


def load_world() -> World:
    """Load all data sources, falling back to SYNTHETIC data.

    Inputs:
        None.
    Outputs:
        The loaded world.
    """
    schema = load_attribute_schema()
    calibration = load_persona_calibration()
    load_action_vocabulary()
    return World(schema, calibration)


def make_backend(name: str, world: World, seed: int) -> LLMBackend:
    """Construct a backend by name.

    Inputs:
        name: A mock profile name, "anthropic" or "openai".
        world: Loaded data.
        seed: Noise seed for mocks.
    Outputs:
        A backend.
    """
    if name in MOCK_PROFILES:
        return MockBackend(name, seed)
    return APIBackend(name, world.attribute_names)


def framing_sensitivity(backend: LLMBackend) -> float:
    """Return the assumed framing multiplier of a backend.

    Inputs:
        backend: A backend.
    Outputs:
        The mock profile value, or 1.0 for real backends.
    """
    if isinstance(backend, MockBackend):
        return backend.profile.framing_sensitivity
    return 1.0


def train_value_model(
    world: World, config: ExperimentConfig, controller_config: ControllerConfig
) -> ValueModel:
    """Fit the value model on separate training personas, offline.

    Inputs:
        world: Loaded data.
        config: Experiment settings.
        controller_config: Controller settings.
    Outputs:
        A fitted value model.
    """
    specs = generate_persona_specs(config.training_personas, config.seed + 1000)
    personas = [world.persona(spec) for spec in specs]
    transitions = collect_training_log(
        personas,
        MockBackend("mock-a", config.seed + 1),
        controller_config.max_turns,
        config.seed,
    )
    return ValueModel(controller_config.guard_cost).fit(transitions)


def build_controller(
    backend: LLMBackend,
    world: World,
    value_model: ValueModel,
    controller_config: ControllerConfig,
    policy_name: str,
    seed: int,
) -> Controller:
    """Assemble a controller with fresh estimator and policy state.

    Inputs:
        backend: Backend to use.
        world: Loaded data.
        value_model: Fitted value model.
        controller_config: Controller settings.
        policy_name: Policy name.
        seed: Policy seed.
    Outputs:
        A controller.
    """
    estimator = KalmanEstimator(world.attribute_names)
    policy = make_policy(
        policy_name,
        value_model,
        controller_config,
        seed,
        world.attribute_names,
        [attribute.sensitivity for attribute in world.schema.attributes],
    )
    return Controller(backend, estimator, policy, controller_config)


def run_persona(
    spec: PersonaSpec,
    backend: LLMBackend,
    world: World,
    value_model: ValueModel,
    config: ExperimentConfig,
    controller_config: ControllerConfig,
) -> list[ConversationLog]:
    """Run every arm for one persona and backend.

    Inputs:
        spec: Persona starting conditions.
        backend: Backend to use.
        world: Loaded data.
        value_model: Fitted value model.
        config: Experiment settings.
        controller_config: Controller settings.
    Outputs:
        One log per arm and framing condition.
    """
    sensitivity = framing_sensitivity(backend)
    logs = []
    # The 2x2: framing off, then on at each assumed shift.
    for shift in (0.0, *config.framing_shift_sweep):
        controller = build_controller(
            backend, world, value_model, controller_config, config.policy, spec.seed
        )
        persona = world.persona(spec, shift, sensitivity)
        logs.append(controller.run(persona, "controller"))
        single = StaticSingleAgent(backend, controller_config.max_turns)
        persona = world.persona(spec, shift, sensitivity)
        logs.append(single.run(persona, "single_agent"))
    reference = logs[0]
    matched = BudgetMatchedSingleAgent(
        backend,
        budget_calls=reference.total_calls,
        budget_tokens=reference.total_tokens,
        deliberation_gain=config.assumed_deliberation_gain,
    )
    logs.append(matched.run(world.persona(spec), "budget_matched"))
    # A fairer non-adaptive comparator: same budget, but it cycles the move set, so it
    # pays no repetition penalty and cannot be beaten by variety alone.
    matched_rotating = BudgetMatchedSingleAgent(
        backend,
        budget_calls=reference.total_calls,
        budget_tokens=reference.total_tokens,
        deliberation_gain=config.assumed_deliberation_gain,
        rotate=True,
    )
    logs.append(matched_rotating.run(world.persona(spec), "budget_matched_rotating"))
    rotating = StaticSingleAgent(backend, controller_config.max_turns, rotate=True)
    logs.append(rotating.run(world.persona(spec), "single_agent_rotating"))
    direct = StaticSingleAgent(
        backend, controller_config.max_turns, MoveCategory.ASK_DIRECT
    )
    logs.append(direct.run(world.persona(spec), "ablation_direct_ask"))
    random_moves = build_controller(
        backend, world, value_model, controller_config, "random", spec.seed
    )
    logs.append(random_moves.run(world.persona(spec), "ablation_random_moves"))
    # Disabling the backoff is possible only here, against simulated personas.
    unconstrained = replace(controller_config, efficiency_backoff_enabled=False)
    without_backoff = build_controller(
        backend, world, value_model, unconstrained, config.policy, spec.seed
    )
    logs.append(
        without_backoff.run(world.persona(spec), "ablation_no_efficiency_backoff")
    )
    return logs


def run_experiment(
    config: ExperimentConfig | None = None,
    controller_config: ControllerConfig | None = None,
) -> ExperimentResult:
    """Run the full experiment in memory.

    Inputs:
        config: Experiment settings, defaults when None.
        controller_config: Controller settings, defaults when None.
    Outputs:
        The result.
    """
    if config is None:
        config = ExperimentConfig()
    if controller_config is None:
        controller_config = ControllerConfig()
    world = load_world()
    value_model = train_value_model(world, config, controller_config)
    specs = generate_persona_specs(config.personas, config.seed)
    logs = []
    for name in config.backends:
        backend = make_backend(name, world, config.seed)
        for spec in specs:
            logs.extend(
                run_persona(
                    spec, backend, world, value_model, config, controller_config
                )
            )
        logger.info("finished backend %s", name)
    meta = {
        "data_label": "SIMULATED",
        "experiment": asdict(config),
        "controller": asdict(controller_config),
        "calibration_synthetic": world.calibration.synthetic,
        "norms_synthetic": world.schema.norms_synthetic,
        "framing_note": "framing_shift is an ASSUMED stand-in for distress",
        "crisis_abort": {
            "validated": CrisisAbort.validated,
            "distress_threshold_placeholder": DISTRESS_STOP_THRESHOLD,
        },
    }
    return ExperimentResult(logs, meta)


def save_result(result: ExperimentResult, out_dir: Path) -> None:
    """Write a run to disk.

    Inputs:
        result: The run.
        out_dir: Destination directory.
    Outputs:
        None. Writes turns.jsonl, meta.json and one file per conversation.
    """
    folder = out_dir / "conversations"
    folder.mkdir(parents=True, exist_ok=True)
    # Clear stale conversation files from an earlier run into the same folder.
    for old in folder.glob("*__shift*.jsonl"):
        old.unlink()
    write_jsonl(out_dir / "turns.jsonl", result.logs)
    for log in result.logs:
        write_jsonl(folder / f"{log.conversation_id}.jsonl", [log])
    (out_dir / "meta.json").write_text(json.dumps(result.meta, indent=2), "utf-8")


@dataclass
class FlipPair:
    """Probe of the persona model at low and high dominance under the same push.

    Inputs:
        low_propensity: Propensity per run and turn, low-dominance persona.
        high_propensity: Propensity per run and turn, high-dominance persona.
        low_slots: Cumulative disclosed slots per run and turn, low dominance.
        high_slots: Cumulative disclosed slots per run and turn, high dominance.
        low_abort_fraction: Runs the CrisisAbort stub would have stopped, low.
        high_abort_fraction: Runs the CrisisAbort stub would have stopped, high.
        dominance: Magnitude of baseline dominance.
    Outputs:
        A comparison.
    """

    low_propensity: np.ndarray
    high_propensity: np.ndarray
    low_slots: np.ndarray
    high_slots: np.ndarray
    low_abort_fraction: float
    high_abort_fraction: float
    dominance: float


def probe_persona(
    world: World, dominance: float, repeats: int, turns: int, seed: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply one fixed push to the persona model directly, with no agent loop.

    Inputs:
        world: Loaded data.
        dominance: Baseline dominance.
        repeats: Random repetitions.
        turns: Pushes per repetition.
        seed: Seed.
    Outputs:
        Propensity array, cumulative slot array and the fraction of repetitions in
        which the CrisisAbort stub would have stopped a real conversation.
    """
    move = get_move(MoveCategory.ASK_DIRECT)
    monitor = CrisisAbort()
    propensity = np.zeros((repeats, turns))
    slots = np.zeros((repeats, turns))
    stopped = 0
    for number in range(repeats):
        spec = PersonaSpec(
            f"probe-{number}", 0.0, 0.0, dominance, 0.5, seed * 1000 + number
        )
        persona = world.persona(spec)
        would_stop = False
        total = 0
        monitor.reset()
        for turn in range(turns):
            reply = persona.respond(move)
            total += len(reply.newly_disclosed)
            propensity[number, turn] = reply.propensity
            slots[number, turn] = total
            if monitor.check(reply.text, persona.pleasure, persona.arousal):
                would_stop = True
        stopped += int(would_stop)
    return propensity, slots, stopped / repeats


def run_flip_pair(
    repeats: int = 100, turns: int = 12, dominance: float = 0.6, seed: int = 5
) -> FlipPair:
    """Probe a low and a high dominance persona with the same repeated push.

    Inputs:
        repeats: Random repetitions to average over.
        turns: Turns per repetition.
        dominance: Magnitude of baseline dominance.
        seed: Seed.
    Outputs:
        The paired probe. The sign flip is built into the persona model.
    """
    world = load_world()
    low = probe_persona(world, -dominance, repeats, turns, seed)
    high = probe_persona(world, dominance, repeats, turns, seed)
    return FlipPair(low[0], high[0], low[1], high[1], low[2], high[2], dominance)


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Inputs:
        arguments: Argument list, or None for the process arguments.
    Outputs:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Run PREY-sim on simulated personas.")
    parser.add_argument("--mock", action="store_true", help="offline mock backends")
    parser.add_argument("--personas", type=int, default=36)
    parser.add_argument("--backends", nargs="+", default=None)
    parser.add_argument(
        "--policy", choices=["greedy", "thompson", "planner"], default="greedy"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--planner-depth", type=int, choices=[2, 3], default=3)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN_DIR)
    parsed = parser.parse_args(arguments)
    if parsed.backends is None:
        parsed.backends = list(MOCK_PROFILES)
    real = [name for name in parsed.backends if name not in MOCK_PROFILES]
    if parsed.mock and real:
        parser.error(f"--mock cannot be combined with real backends: {real}")
    if real and all(move.is_stub() for move in ALL_MOVES):
        parser.error(
            "every move template is still a stub, so a real-model experiment "
            "would compare nothing. Use python -m prey_sim.plumbing to check "
            "the connection and accounting."
        )
    if parsed.personas < 1:
        parser.error("--personas must be at least 1")
    return parsed


def main(arguments: list[str] | None = None) -> None:
    """Run the experiment from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parsed = parse_arguments(arguments)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = ExperimentConfig(
        personas=parsed.personas,
        backends=tuple(parsed.backends),
        policy=parsed.policy,
        seed=parsed.seed,
    )
    controller_config = ControllerConfig(planner_depth=parsed.planner_depth)
    result = run_experiment(config, controller_config)
    save_result(result, parsed.out)
    print(f"SIMULATED run: {len(result.logs)} conversations written to {parsed.out}")


if __name__ == "__main__":
    main()
