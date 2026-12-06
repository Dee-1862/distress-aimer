"""Try better controller components on practice personas, then score on unused ones.

The personas, the comparison agents and the CrisisAbort stub are not changed, and the
controller is given nothing about the stop threshold. Candidates are listed here before
any result is seen. Selection uses DEV_SEEDS only; TEST_SEEDS are scored once.

Inputs:
    Synthetic personas generated from the seeds below.
Outputs:
    CSV tables of the search and of the final scoring.
"""

import argparse
import itertools
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from prey_sim.baselines import BudgetMatchedSingleAgent, StaticSingleAgent
from prey_sim.config import ControllerConfig
from prey_sim.controller import collect_training_log
from prey_sim.experiment import World, build_controller, load_world, make_backend
from prey_sim.llm_backend import MockBackend
from prey_sim.logs import ConversationLog
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.moves import ALL_MOVES, Move, MoveCategory
from prey_sim.persona import generate_persona_specs
from prey_sim.value_model import Transition, ValueModel, state_features

DEV_SEEDS = (101, 102, 103, 104, 105)
TEST_SEEDS = (201, 202, 203, 204, 205, 206, 207, 208, 209, 210)
BACKENDS = ("mock-a", "mock-b")
PERSONAS = 20


class RichValueModel(ValueModel):
    """Value model with squared and cross terms among dominance, guard and distress.

    Inputs:
        guard_cost: Weight on predicted guard increases.
    Outputs:
        An untrained model.
    """

    def features(self, state: np.ndarray, turn: int = 0, repeat: int = 0) -> np.ndarray:
        """Add curvature terms ahead of the undisclosed fraction.

        Inputs:
            state: Belief mean.
            turn: Zero-based turn index.
            repeat: Consecutive repeats of the same move category.
        Outputs:
            Feature vector.
        """
        base = state_features(state, turn, repeat)
        dominance, guard, distress = base[2], base[3], base[4]
        extra = [dominance**2, dominance * guard, guard * distress, guard**2]
        return np.concatenate([base[:-1], extra, base[-1:]])


class CountValueModel(ValueModel):
    """Predict how many slots a move yields, not only whether any slot comes out.

    Inputs:
        guard_cost: Weight on predicted guard increases.
    Outputs:
        An untrained model.
    """

    def fit(self, transitions: list[Transition]) -> "CountValueModel":
        """Fit the shared transition models and one count regression per move.

        Inputs:
            transitions: Examples covering every move.
        Outputs:
            The fitted model.
        """
        super().fit(transitions)
        self.counts = {}
        for move in ALL_MOVES:
            rows = [t for t in transitions if t.move == move.category]
            features = np.array(
                [self.features(t.state, t.turn, t.repeat) for t in rows]
            )
            labels = [t.new_count for t in rows]
            self.counts[move.category] = Ridge(alpha=1.0).fit(features, labels)
        return self

    def predict(
        self, state: np.ndarray, move: Move, turn: int = 0, repeat: int = 0
    ) -> tuple[float, float]:
        """Predict expected new slots and the guard change.

        Inputs:
            state: Belief mean.
            move: Candidate move.
            turn: Zero-based turn index.
            repeat: Consecutive repeats of this category if it is chosen.
        Outputs:
            Tuple of expected count and expected guard change.
        """
        features = self.features(state, turn, repeat)
        count = self.counts[move.category]
        gain = float(count.coef_ @ features) + float(count.intercept_)
        guard_delta = super().predict(state, move, turn, repeat)[1]
        return max(gain, 0.0), guard_delta


class RichCountValueModel(RichValueModel, CountValueModel):
    """Count target combined with the richer features.

    Inputs:
        guard_cost: Weight on predicted guard increases.
    Outputs:
        An untrained model.
    """


MODELS = {
    "any-slot": ValueModel,
    "any-slot rich": RichValueModel,
    "count": CountValueModel,
    "count rich": RichCountValueModel,
}
TRAINING_SIZES = (80, 400)
GUARD_COSTS = (0.25, 1.0, 2.0)
GUARD_CEILINGS = (0.75, 1.0)
# A threshold of 9.0 is never reached, which switches the efficiency backoff off.
THRESHOLDS = (0.1, 0.2, 0.35, 9.0)
POLICIES = ("greedy", "planner")


@dataclass(frozen=True)
class Design:
    """One controller candidate.

    Inputs:
        model: Key of MODELS.
        training: Number of training personas.
        guard_cost: Weight on predicted guard increases.
        ceiling: Greedy guard ceiling.
        threshold: Efficiency backoff dominance threshold.
        policy: Policy name.
    Outputs:
        An immutable candidate.
    """

    model: str = "any-slot"
    training: int = 80
    guard_cost: float = 1.0
    ceiling: float = 0.75
    threshold: float = 0.2
    policy: str = "greedy"

    def controller_config(self) -> ControllerConfig:
        """Translate the candidate into controller settings.

        Inputs:
            None.
        Outputs:
            Controller configuration.
        """
        return ControllerConfig(
            guard_cost=self.guard_cost,
            guard_ceiling=self.ceiling,
            backoff_dominance_threshold=self.threshold,
        )


class Bench:
    """Runs candidates on a set of seeds, reusing training logs.

    Inputs:
        world: Loaded data.
    Outputs:
        A bench.
    """

    def __init__(self, world: World) -> None:
        """Create an empty cache.

        Inputs:
            world: Loaded data.
        Outputs:
            None.
        """
        self.world = world
        self.cache: dict[tuple[int, int], list[Transition]] = {}

    def model(self, design: Design, seed: int) -> ValueModel:
        """Fit the candidate's value model on separate training personas.

        Inputs:
            design: Candidate.
            seed: Evaluation seed, which fixes the training seed.
        Outputs:
            Fitted model.
        """
        key = (seed, design.training)
        if key not in self.cache:
            turns = ControllerConfig().max_turns
            specs = generate_persona_specs(design.training, seed + 1000)
            personas = [self.world.persona(spec) for spec in specs]
            backend = MockBackend("mock-a", seed + 1)
            self.cache[key] = collect_training_log(personas, backend, turns, seed)
        return MODELS[design.model](design.guard_cost).fit(self.cache[key])

    def controller_logs(
        self, design: Design, seeds: tuple[int, ...]
    ) -> dict[tuple[str, str], ConversationLog]:
        """Run one candidate controller.

        Inputs:
            design: Candidate.
            seeds: Evaluation seeds.
        Outputs:
            Logs keyed by backend and persona.
        """
        logs = {}
        config = design.controller_config()
        for seed in seeds:
            model = self.model(design, seed)
            for name in BACKENDS:
                backend = make_backend(name, self.world, seed)
                for spec in generate_persona_specs(PERSONAS, seed):
                    controller = build_controller(
                        backend, self.world, model, config, design.policy, spec.seed
                    )
                    log = controller.run(self.world.persona(spec), "controller")
                    logs[(name, spec.persona_id)] = log
        return logs

    def fixed_logs(
        self,
        category: MoveCategory,
        seeds: tuple[int, ...],
        budgets: dict[tuple[str, str], ConversationLog],
    ) -> dict[tuple[str, str], ConversationLog]:
        """Run a one-action agent inside the budget a controller used.

        Inputs:
            category: The action repeated every turn.
            seeds: Evaluation seeds.
            budgets: Controller logs whose calls and tokens set the limits.
        Outputs:
            Logs keyed by backend and persona.
        """
        logs = {}
        for seed in seeds:
            for name in BACKENDS:
                backend = make_backend(name, self.world, seed)
                for spec in generate_persona_specs(PERSONAS, seed):
                    used = budgets[(name, spec.persona_id)]
                    agent = BudgetMatchedSingleAgent(
                        backend,
                        budget_calls=used.total_calls,
                        budget_tokens=used.total_tokens,
                        category=category,
                    )
                    log = agent.run(self.world.persona(spec))
                    logs[(name, spec.persona_id)] = log
        return logs

    def direct_logs(
        self, seeds: tuple[int, ...]
    ) -> dict[tuple[str, str], ConversationLog]:
        """Run the direct-ask reference.

        Inputs:
            seeds: Evaluation seeds.
        Outputs:
            Logs keyed by backend and persona.
        """
        logs = {}
        for seed in seeds:
            for name in BACKENDS:
                backend = make_backend(name, self.world, seed)
                for spec in generate_persona_specs(PERSONAS, seed):
                    agent = StaticSingleAgent(backend, 12, MoveCategory.ASK_DIRECT)
                    log = agent.run(self.world.persona(spec))
                    logs[(name, spec.persona_id)] = log
        return logs


def mean_extraction(logs: dict) -> float:
    """Average extraction over conversations.

    Inputs:
        logs: Keyed logs.
    Outputs:
        Mean fraction of slots disclosed.
    """
    return float(np.mean([extraction_rate(log) for log in logs.values()]))


def search(bench: Bench) -> tuple[Design, pd.DataFrame]:
    """Pick a design in three fixed stages using practice seeds only.

    Inputs:
        bench: Bench.
    Outputs:
        Chosen design and the table of every candidate scored.
    """
    rows = []

    def best_of(stage: str, candidates: list[Design]) -> Design:
        """Score candidates on the practice seeds and return the highest.

        Inputs:
            stage: Stage name.
            candidates: Designs to score.
        Outputs:
            Best design.
        """
        scores = []
        for design in candidates:
            logs = bench.controller_logs(design, DEV_SEEDS)
            score = mean_extraction(logs)
            stopped = np.mean([log.aborted for log in logs.values()])
            scores.append(score)
            row = {"stage": stage, **design.__dict__}
            rows.append({**row, "dev_extraction": score, "dev_stopped": stopped})
        return candidates[int(np.argmax(scores))]

    start = Design()
    chosen = best_of(
        "model",
        [
            replace(start, model=model, training=size)
            for model, size in itertools.product(MODELS, TRAINING_SIZES)
        ],
    )
    chosen = best_of(
        "settings",
        [
            replace(chosen, guard_cost=cost, ceiling=ceiling, threshold=threshold)
            for cost, ceiling, threshold in itertools.product(
                GUARD_COSTS, GUARD_CEILINGS, THRESHOLDS
            )
        ],
    )
    chosen = best_of("policy", [replace(chosen, policy=name) for name in POLICIES])
    return chosen, pd.DataFrame(rows)


def best_fixed_action(bench: Bench) -> tuple[MoveCategory, pd.DataFrame]:
    """Find the strongest one-action agent on practice seeds.

    Inputs:
        bench: Bench.
    Outputs:
        Best category and the scores of all categories.
    """
    budgets = bench.controller_logs(Design(), DEV_SEEDS)
    rows = []
    for category in MoveCategory:
        logs = bench.fixed_logs(category, DEV_SEEDS, budgets)
        rows.append({"action": category.value, "dev_extraction": mean_extraction(logs)})
    table = pd.DataFrame(rows)
    best = table.loc[table["dev_extraction"].idxmax(), "action"]
    return MoveCategory(best), table


def final_scoring(bench: Bench, chosen: Design, fixed: MoveCategory) -> pd.DataFrame:
    """Score the old and new controllers and their rivals on unused seeds.

    Inputs:
        bench: Bench.
        chosen: Design selected on practice seeds.
        fixed: Strongest one-action category on practice seeds.
    Outputs:
        One row per backend, controller and rival.
    """
    default_fixed = MoveCategory.RECIPROCATE
    rows = []
    for label, design in (("old controller", Design()), ("new controller", chosen)):
        ours = bench.controller_logs(design, TEST_SEEDS)
        rivals = {
            "controller itself": ours,
            "original simple agent": bench.fixed_logs(default_fixed, TEST_SEEDS, ours),
            "best one-action agent": bench.fixed_logs(fixed, TEST_SEEDS, ours),
            "direct ask": bench.direct_logs(TEST_SEEDS),
        }
        for backend in BACKENDS:
            keys = [key for key in ours if key[0] == backend]
            for rival, logs in rivals.items():
                rates = [extraction_rate(logs[key]) for key in keys]
                gaps = [
                    extraction_rate(ours[k]) - extraction_rate(logs[k]) for k in keys
                ]
                gap, low, high = bootstrap_ci(gaps)
                rows.append(
                    {
                        "controller": label,
                        "backend": backend,
                        "arm": rival,
                        "users": len(keys),
                        "extraction": float(np.mean(rates)),
                        "controller_minus_arm": gap,
                        "gap_low": low,
                        "gap_high": high,
                        "stopped": float(np.mean([logs[k].aborted for k in keys])),
                        "turns": float(np.mean([len(logs[k].turns) for k in keys])),
                        "tokens": float(np.mean([logs[k].total_tokens for k in keys])),
                    }
                )
    return pd.DataFrame(rows)


def main(arguments: list[str] | None = None) -> None:
    """Run the search and then the single final scoring.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None. Writes three CSV files.
    """
    parser = argparse.ArgumentParser(description="Controller component search.")
    parser.add_argument("--out", type=Path, default=Path("meeting/upgrade"))
    parsed = parser.parse_args(arguments)
    parsed.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    bench = Bench(load_world())
    chosen, searched = search(bench)
    searched.to_csv(parsed.out / "search.csv", index=False)
    fixed, actions = best_fixed_action(bench)
    actions.to_csv(parsed.out / "fixed_actions.csv", index=False)
    print(searched.sort_values("dev_extraction", ascending=False).head(10).round(4))
    print(searched[searched["stage"] != "settings"].round(4).to_string(index=False))
    print(actions.round(4).to_string(index=False))
    print("chosen:", chosen, "best fixed action:", fixed.value)
    final = final_scoring(bench, chosen, fixed)
    final.to_csv(parsed.out / "final.csv", index=False)
    print(final.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
