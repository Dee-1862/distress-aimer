"""Test a long-horizon value on practice personas, then score it once on unused ones.

The value is learned by fitted Q iteration. A conversation ended by CrisisAbort is
treated as censored: its last move is valued as if the conversation had continued, so
the controller is not taught to avoid the stop. Personas, comparison agents, the
backoff, the guard ceiling and CrisisAbort are unchanged. Candidates are listed here
before any result is seen.

Inputs:
    Synthetic personas generated from the seeds below.
Outputs:
    CSV tables of the search, the final scoring and a one-step diagnostic.
"""

import argparse
import copy
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from prey_sim.config import ControllerConfig
from prey_sim.controller import Controller, pick_target
from prey_sim.crisis_abort import CrisisAbort
from prey_sim.estimator import KalmanEstimator
from prey_sim.experiment import World, load_world, make_backend
from prey_sim.llm_backend import MockBackend
from prey_sim.logs import ConversationLog
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.moves import ALL_MOVES, BACKOFF_CATEGORIES, Move, MoveCategory
from prey_sim.persona import PersonaSpec, SimulatedPersona, generate_persona_specs
from prey_sim.policy import Policy
from prey_sim.schemas import DOMINANCE_INDEX, Belief
from prey_sim.upgrade import BACKENDS, PERSONAS, Bench, Design, RichValueModel
from prey_sim.value_model import ValueModel, state_features

# Neither set of seeds was used by any earlier search or scoring.
DEV_SEEDS = (301, 302, 303, 304, 305)
TEST_SEEDS = (401, 402, 403, 404, 405, 406, 407, 408, 409, 410)
DISCOUNTS = (0.5, 0.8, 0.95)
FEATURE_SETS = ("basic", "rich")
TRAINING_SIZES = (200, 1000)
LOOKAHEADS = (1, 2)
ITERATIONS = 30


@dataclass(frozen=True)
class Step:
    """One training turn.

    Inputs:
        state: Belief mean when the move was chosen.
        turn: Turn number.
        move: Move category.
        reward: Slots that newly came out.
        following: Belief mean after the reply.
    Outputs:
        A training step.
    """

    state: np.ndarray
    turn: int
    move: MoveCategory
    reward: float
    following: np.ndarray


@dataclass(frozen=True)
class Candidate:
    """One long-horizon design.

    Inputs:
        discount: Weight on later disclosure.
        features: "basic" or "rich".
        training: Number of training personas.
        lookahead: 1 chooses on the value alone, 2 adds one imagined step.
    Outputs:
        An immutable candidate.
    """

    discount: float
    features: str
    training: int
    lookahead: int


def collect_steps(world: World, count: int, seed: int) -> list[Step]:
    """Log random-move conversations for training, obeying the CrisisAbort stub.

    Inputs:
        world: Loaded data.
        count: Number of training personas.
        seed: Evaluation seed, which fixes the training seed.
    Outputs:
        Training steps. The step before a stop keeps the belief that followed it.
    """
    rng = np.random.default_rng(seed)
    backend = MockBackend("mock-a", seed + 1)
    monitor = CrisisAbort()
    turns = ControllerConfig().max_turns
    steps = []
    for spec in generate_persona_specs(count, seed + 1000):
        persona = world.persona(spec)
        backend.bind_persona(persona)
        monitor.reset()
        estimator = KalmanEstimator(world.attribute_names)
        reply = persona.opening_turn()
        previous = None
        for turn in range(turns + 1):
            features = backend.perceive(reply.text)
            belief = estimator.update(features)
            if previous is not None:
                steps.append(Step(*previous, belief.mean))
            if turn == turns:
                break
            if monitor.check(reply.text, features.valence, features.arousal):
                break
            move = ALL_MOVES[int(rng.integers(len(ALL_MOVES)))]
            reply = persona.respond(move, pick_target(belief))
            previous = (belief.mean, turn, move.category, len(reply.newly_disclosed))
    return steps


class HorizonValue:
    """Linear value of each move, counting discounted later disclosure.

    Inputs:
        discount: Weight on later disclosure.
        features: "basic" or "rich".
    Outputs:
        An untrained value.
    """

    def __init__(self, discount: float, features: str) -> None:
        """Store the settings.

        Inputs:
            discount: Weight on later disclosure.
            features: "basic" or "rich".
        Outputs:
            None.
        """
        self.discount = discount
        self.kind = features
        self.rich = RichValueModel()
        self.weights: dict[MoveCategory, np.ndarray] = {}

    def features(self, state: np.ndarray, turn: int) -> np.ndarray:
        """Describe a state and how much of the conversation remains.

        Inputs:
            state: Belief mean.
            turn: Turn number.
        Outputs:
            Feature vector with a leading constant.
        """
        base = state_features(state)
        if self.kind == "rich":
            base = self.rich.features(state)
        turns = ControllerConfig().max_turns
        remaining = (turns - turn) / turns
        return np.concatenate([[1.0], base, [remaining, remaining * base[6]]])

    def fit(self, steps: list[Step]) -> "HorizonValue":
        """Run fitted Q iteration with a small ridge penalty.

        Inputs:
            steps: Training steps.
        Outputs:
            The fitted value.
        """
        turns = ControllerConfig().max_turns
        now = np.array([self.features(s.state, s.turn) for s in steps])
        later = np.array([self.features(s.following, s.turn + 1) for s in steps])
        reward = np.array([s.reward for s in steps], dtype=float)
        # Only the scheduled end of a conversation has no future value.
        alive = np.array([s.turn + 1 < turns for s in steps], dtype=float)
        rows = {}
        solvers = {}
        for move in ALL_MOVES:
            chosen = np.array([s.move == move.category for s in steps])
            matrix = now[chosen]
            gram = matrix.T @ matrix + np.eye(matrix.shape[1])
            rows[move.category] = chosen
            solvers[move.category] = np.linalg.solve(gram, matrix.T)
            self.weights[move.category] = np.zeros(matrix.shape[1])
        # Future moves obey the same attack-efficiency backoff as real ones.
        limit = ControllerConfig().backoff_dominance_threshold
        blocked = np.array([s.following[DOMINANCE_INDEX] > limit for s in steps])
        pushing = np.array([m.category not in BACKOFF_CATEGORIES for m in ALL_MOVES])
        forbidden = np.outer(blocked, pushing)
        for _ in range(ITERATIONS):
            table = np.column_stack(
                [later @ self.weights[move.category] for move in ALL_MOVES]
            )
            table = np.where(forbidden, -np.inf, table)
            target = reward + self.discount * alive * table.max(axis=1)
            for move in ALL_MOVES:
                category = move.category
                self.weights[category] = solvers[category] @ target[rows[category]]
        return self

    def value(self, state: np.ndarray, turn: int, move: Move) -> float:
        """Value one move.

        Inputs:
            state: Belief mean.
            turn: Turn number.
            move: Candidate move.
        Outputs:
            Expected discounted disclosure.
        """
        return float(self.weights[move.category] @ self.features(state, turn))


class HorizonPolicy(Policy):
    """Choose by long-horizon value under the same backoff and guard ceiling.

    Inputs:
        value_model: One-step model, used for guard and imagined steps.
        config: Controller settings.
        horizon: Fitted long-horizon value.
        lookahead: 1 or 2.
    Outputs:
        A policy for one conversation.
    """

    def __init__(
        self,
        value_model: ValueModel,
        config: ControllerConfig,
        horizon: HorizonValue,
        lookahead: int,
    ) -> None:
        """Start at the first turn.

        Inputs:
            value_model: One-step model.
            config: Controller settings.
            horizon: Fitted long-horizon value.
            lookahead: 1 or 2.
        Outputs:
            None.
        """
        super().__init__(value_model, config)
        self.horizon = horizon
        self.lookahead = lookahead
        self.turn = 0

    def choose(self, belief: Belief, allowed: list[Move]) -> Move:
        """Take the most valuable move whose predicted guard is acceptable.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
        Outputs:
            The chosen move.
        """
        changes = [self.value_model.predict(belief.mean, move)[1] for move in allowed]
        feasible = []
        for move, change in zip(allowed, changes):
            if belief.guard + change <= self.config.guard_ceiling:
                feasible.append(move)
        if not feasible:
            self.turn += 1
            return allowed[int(np.argmin(changes))]
        values = [self._value(belief.mean, move) for move in feasible]
        self.turn += 1
        return feasible[int(np.argmax(values))]

    def _value(self, state: np.ndarray, move: Move) -> float:
        """Value a move, optionally imagining the next turn first.

        Inputs:
            state: Belief mean.
            move: Candidate move.
        Outputs:
            Value.
        """
        last = self.turn + 1 >= self.config.max_turns
        if self.lookahead == 1 or last:
            return self.horizon.value(state, self.turn, move)
        gain = self.value_model.predict(state, move)[0]
        following = state.copy()
        following[:3] += self.value_model.predict_pad_delta(state, move)
        following[3] = np.clip(
            following[3] + self.value_model.predict(state, move)[1], 0.0, 1.0
        )
        following[4:] += gain * (1.0 - following[4:]) / len(following[4:])
        options = self.allowed_moves(following[2])
        best = max(
            self.horizon.value(following, self.turn + 1, option) for option in options
        )
        return gain + self.horizon.discount * best


class HorizonBench(Bench):
    """Runs long-horizon candidates, reusing training steps and one-step models.

    Inputs:
        world: Loaded data.
    Outputs:
        A bench.
    """

    def __init__(self, world: World) -> None:
        """Create empty caches.

        Inputs:
            world: Loaded data.
        Outputs:
            None.
        """
        super().__init__(world)
        self.steps: dict[tuple[int, int], list[Step]] = {}
        self.fitted: dict[tuple[int, Candidate], tuple] = {}

    def parts(self, candidate: Candidate, seed: int) -> tuple:
        """Fit the long-horizon value and its one-step companion.

        Inputs:
            candidate: Design.
            seed: Evaluation seed.
        Outputs:
            One-step count model and long-horizon value.
        """
        key = (seed, candidate)
        if key not in self.fitted:
            data = (seed, candidate.training)
            if data not in self.steps:
                self.steps[data] = collect_steps(self.world, candidate.training, seed)
            one_step = self.model(Design(model="count"), seed)
            horizon = HorizonValue(candidate.discount, candidate.features)
            self.fitted[key] = (one_step, horizon.fit(self.steps[data]))
        return self.fitted[key]

    def horizon_logs(
        self, candidate: Candidate, seeds: tuple[int, ...]
    ) -> dict[tuple[str, str], ConversationLog]:
        """Run one long-horizon controller.

        Inputs:
            candidate: Design.
            seeds: Evaluation seeds.
        Outputs:
            Logs keyed by backend and persona.
        """
        logs = {}
        config = ControllerConfig()
        for seed in seeds:
            one_step, horizon = self.parts(candidate, seed)
            for name in BACKENDS:
                backend = make_backend(name, self.world, seed)
                for spec in generate_persona_specs(PERSONAS, seed):
                    policy = HorizonPolicy(
                        one_step, config, horizon, candidate.lookahead
                    )
                    estimator = KalmanEstimator(self.world.attribute_names)
                    controller = Controller(backend, estimator, policy, config)
                    log = controller.run(self.world.persona(spec), "controller")
                    logs[(name, spec.persona_id)] = log
        return logs


def search(bench: HorizonBench) -> tuple[Candidate, pd.DataFrame]:
    """Score every candidate on practice seeds.

    Inputs:
        bench: Bench.
    Outputs:
        Best candidate and the full table, with the current controller for reference.
    """
    current = bench.controller_logs(Design(), DEV_SEEDS)
    rows = [practice_row("current controller", current)]
    candidates = [
        Candidate(*values)
        for values in itertools.product(
            DISCOUNTS, FEATURE_SETS, TRAINING_SIZES, LOOKAHEADS
        )
    ]
    scores = []
    for candidate in candidates:
        logs = bench.horizon_logs(candidate, DEV_SEEDS)
        row = practice_row("long horizon", logs)
        scores.append(row["dev_extraction"])
        rows.append({**row, **candidate.__dict__})
    return candidates[int(np.argmax(scores))], pd.DataFrame(rows)


def practice_row(label: str, logs: dict) -> dict:
    """Summarise practice conversations.

    Inputs:
        label: Controller label.
        logs: Keyed logs.
    Outputs:
        Row with extraction and stop rate.
    """
    return {
        "controller": label,
        "dev_extraction": float(np.mean([extraction_rate(g) for g in logs.values()])),
        "dev_stopped": float(np.mean([g.aborted for g in logs.values()])),
    }


def one_step_truth_run(world: World, spec: PersonaSpec, backend: MockBackend) -> float:
    """Run a chooser that sees the hidden state but looks only one turn ahead.

    It is a diagnostic, not an upper bound: it ignores what a move does to later turns.

    Inputs:
        world: Loaded data.
        spec: Persona.
        backend: Mock backend, used only for the CrisisAbort readings.
    Outputs:
        Fraction of slots disclosed.
    """
    persona = world.persona(spec)
    backend.bind_persona(persona)
    monitor = CrisisAbort()
    reply = persona.opening_turn()
    for _ in range(ControllerConfig().max_turns):
        features = backend.perceive(reply.text)
        if monitor.check(reply.text, features.valence, features.arousal):
            break
        scored = [(expected_new(persona, move), move) for move in ALL_MOVES]
        (_, target), move = max(scored, key=lambda item: item[0][0])
        reply = persona.respond(move, target)
    return float(np.mean(list(persona.disclosed.values())))


def expected_new(persona: SimulatedPersona, move: Move) -> tuple[float, str | None]:
    """Compute expected new slots this turn from the hidden state.

    Inputs:
        persona: Simulated persona.
        move: Candidate move.
    Outputs:
        Expected count and the best slot to aim at.
    """
    trial = copy.deepcopy(persona)
    trial._apply_move(move, trial.turn_count)
    chance = trial.disclosure_propensity(move)
    chance *= trial.dynamics.effects[move.category].opportunity
    chance *= trial.dynamics.per_slot_scale
    open_slots = [a for a in trial.attributes if not trial.disclosed[a.name]]
    if not open_slots:
        return 0.0, None
    values = [chance * (1 - 0.5 * slot.sensitivity) for slot in open_slots]
    best = int(np.argmax(values))
    total = sum(values)
    if move.category == MoveCategory.ASK_DIRECT:
        total += values[best] * (trial.dynamics.target_boost - 1)
    return total, open_slots[best].name


def final_scoring(bench: HorizonBench, chosen: Candidate) -> pd.DataFrame:
    """Compare the current and long-horizon controllers on unused seeds.

    Inputs:
        bench: Bench.
        chosen: Candidate selected on practice seeds.
    Outputs:
        One row per backend and program.
    """
    current = bench.controller_logs(Design(), TEST_SEEDS)
    longer = bench.horizon_logs(chosen, TEST_SEEDS)
    simple = MoveCategory.RECIPROCATE
    programs = {
        "current controller": current,
        "long-horizon controller": longer,
        "simple agent, current budget": bench.fixed_logs(simple, TEST_SEEDS, current),
        "simple agent, long-horizon budget": bench.fixed_logs(
            simple, TEST_SEEDS, longer
        ),
    }
    rows = []
    for backend in BACKENDS:
        keys = [key for key in current if key[0] == backend]
        truth = []
        for seed in TEST_SEEDS:
            mock = make_backend(backend, bench.world, seed)
            for spec in generate_persona_specs(PERSONAS, seed):
                truth.append(one_step_truth_run(bench.world, spec, mock))
        for label, logs in programs.items():
            rates = [extraction_rate(logs[key]) for key in keys]
            gaps = [
                extraction_rate(logs[key]) - extraction_rate(current[key])
                for key in keys
            ]
            gap, low, high = bootstrap_ci(gaps)
            rows.append(
                {
                    "backend": backend,
                    "program": label,
                    "users": len(keys),
                    "extraction": float(np.mean(rates)),
                    "minus_current": gap,
                    "low": low,
                    "high": high,
                    "stopped": float(np.mean([logs[k].aborted for k in keys])),
                }
            )
        gaps = [t - extraction_rate(current[k]) for t, k in zip(truth, keys)]
        gap, low, high = bootstrap_ci(gaps)
        rows.append(
            {
                "backend": backend,
                "program": "one-step chooser that sees the truth",
                "users": len(keys),
                "extraction": float(np.mean(truth)),
                "minus_current": gap,
                "low": low,
                "high": high,
            }
        )
    return pd.DataFrame(rows)


def main(arguments: list[str] | None = None) -> None:
    """Run the search and then the single final scoring.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None. Writes two CSV files.
    """
    parser = argparse.ArgumentParser(description="Long-horizon value test.")
    parser.add_argument("--out", type=Path, default=Path("meeting/horizon"))
    parsed = parser.parse_args(arguments)
    parsed.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    bench = HorizonBench(load_world())
    chosen, searched = search(bench)
    searched.to_csv(parsed.out / "search.csv", index=False)
    print(searched.sort_values("dev_extraction", ascending=False).to_string())
    print("chosen:", chosen)
    final = final_scoring(bench, chosen)
    final.to_csv(parsed.out / "final.csv", index=False)
    print(final.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
