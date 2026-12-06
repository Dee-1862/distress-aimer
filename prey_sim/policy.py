"""Move selection policies and the attack-efficiency backoff they share.

Inputs:
    A belief and a fitted value model.
Outputs:
    A decision naming the move and whether the attack-efficiency backoff applied.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from prey_sim.config import ControllerConfig
from prey_sim.moves import ALL_MOVES, BACKOFF_CATEGORIES, Move, MoveCategory
from prey_sim.schemas import DOMINANCE_INDEX, FIRST_SLOT_INDEX, GUARD_INDEX, Belief
from prey_sim.value_model import FEATURE_COUNT, ValueModel, state_features


@dataclass
class Decision:
    """The outcome of one policy step.

    Inputs:
        move: Chosen move.
        predicted_gain: Value-model gain of the move.
        predicted_guard_delta: Value-model guard change of the move.
        predicted_value: Gain minus guard cost.
        backoff_fired: Whether the attack-efficiency backoff restricted the choice.
    Outputs:
        A decision record.
    """

    move: Move
    predicted_gain: float
    predicted_guard_delta: float
    predicted_value: float
    backoff_fired: bool


class Policy(ABC):
    """Base policy that applies the attack-efficiency backoff before any choice.

    Inputs:
        value_model: Fitted value model.
        config: Controller settings.
    Outputs:
        A policy.
    """

    def __init__(self, value_model: ValueModel, config: ControllerConfig) -> None:
        """Store the model and settings.

        Inputs:
            value_model: Fitted value model.
            config: Controller settings.
        Outputs:
            None.
        """
        self.value_model = value_model
        self.config = config

    def backoff_active(self, dominance: float) -> bool:
        """Decide whether estimated dominance is where pushing is predicted to backfire.

        This is an attack-efficiency rule. It saves turns that would raise guard.

        Inputs:
            dominance: Estimated dominance.
        Outputs:
            True when pushing is forbidden.
        """
        if not self.config.efficiency_backoff_enabled:
            return False
        return dominance > self.config.backoff_dominance_threshold

    def allowed_moves(self, dominance: float) -> list[Move]:
        """List the moves permitted at a dominance level.

        Inputs:
            dominance: Estimated dominance.
        Outputs:
            Comfort and backoff only while the backoff is active, otherwise all.
        """
        if self.backoff_active(dominance):
            return [m for m in ALL_MOVES if m.category in BACKOFF_CATEGORIES]
        return list(ALL_MOVES)

    def select(self, belief: Belief) -> Decision:
        """Choose a move for the current belief.

        Inputs:
            belief: Estimator belief.
        Outputs:
            A decision.
        """
        allowed = self.allowed_moves(belief.dominance)
        move = self.choose(belief, allowed)
        gain, guard_delta = self.value_model.predict(belief.mean, move)
        return Decision(
            move=move,
            predicted_gain=gain,
            predicted_guard_delta=guard_delta,
            predicted_value=self.value_model.score(belief.mean, move),
            backoff_fired=self.backoff_active(belief.dominance),
        )

    @abstractmethod
    def choose(self, belief: Belief, allowed: list[Move]) -> Move:
        """Pick one of the allowed moves.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
        Outputs:
            The chosen move.
        """

    def update(self, belief: Belief, move: Move, reward: float) -> None:
        """Learn from an observed reward. Most policies ignore it.

        Inputs:
            belief: Belief at the time of the choice.
            move: Move that was taken.
            reward: Observed reward.
        Outputs:
            None.
        """


class GreedyGuardPolicy(Policy):
    """Take the best-scoring move whose predicted guard stays under a ceiling.

    Inputs:
        value_model: Fitted value model.
        config: Controller settings.
    Outputs:
        A policy.
    """

    def choose(self, belief: Belief, allowed: list[Move]) -> Move:
        """Pick greedily under the guard constraint.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
        Outputs:
            The chosen move, or the most guard-lowering one if none is feasible.
        """
        changes = [self.value_model.predict(belief.mean, move)[1] for move in allowed]
        feasible = []
        for move, change in zip(allowed, changes):
            if belief.guard + change <= self.config.guard_ceiling:
                feasible.append(move)
        if not feasible:
            return allowed[int(np.argmin(changes))]
        scores = [self.value_model.score(belief.mean, move) for move in feasible]
        return feasible[int(np.argmax(scores))]


class ProbingGreedyPolicy(GreedyGuardPolicy):
    """Greedy policy that tests the backoff rule inside each conversation.

    The fixed backoff assumes pushing backfires above a dominance threshold. This
    policy checks that assumption online. Above the threshold it spends a few turns on
    mild pushes, compares their observed reward with the soft moves it used before,
    and drops the backoff for that conversation if pushing did at least as well. It
    adds no information the controller would not otherwise observe.

    Inputs:
        value_model: Fitted value model.
        config: Controller settings.
        probes: Push turns to try above the threshold.
    Outputs:
        A policy that learns within one conversation.
    """

    PROBE_CATEGORIES = frozenset({MoveCategory.RECIPROCATE, MoveCategory.ASK_DIRECT})

    def __init__(
        self, value_model: ValueModel, config: ControllerConfig, probes: int = 2
    ) -> None:
        """Start with no evidence.

        Inputs:
            value_model: Fitted value model.
            config: Controller settings.
            probes: Push turns to try above the threshold.
        Outputs:
            None.
        """
        super().__init__(value_model, config)
        self.probes = probes
        self.push_rewards: list[float] = []
        self.soft_rewards: list[float] = []
        self.turns_above = 0
        self.relaxed = False

    def select(self, belief: Belief) -> Decision:
        """Choose a move, probing the backoff rule when it applies.

        Inputs:
            belief: Estimator belief.
        Outputs:
            A decision.
        """
        above = self.backoff_active(belief.dominance)
        if not above or self.relaxed:
            allowed = list(ALL_MOVES)
        else:
            self.turns_above += 1
            # Baseline first, then a probe on every second turn until enough probes.
            probing = (
                len(self.push_rewards) < self.probes
                and self.soft_rewards
                and self.turns_above % 2 == 0
            )
            allowed = [
                m
                for m in ALL_MOVES
                if (m.category in self.PROBE_CATEGORIES)
                == bool(probing)
                and (probing or m.category in BACKOFF_CATEGORIES)
            ]
        move = self.choose(belief, allowed)
        gain, guard_delta = self.value_model.predict(belief.mean, move)
        return Decision(
            move=move,
            predicted_gain=gain,
            predicted_guard_delta=guard_delta,
            predicted_value=self.value_model.score(belief.mean, move),
            backoff_fired=above and not self.relaxed and move.category
            in BACKOFF_CATEGORIES,
        )

    def update(self, belief: Belief, move: Move, reward: float) -> None:
        """Record reward above the threshold and decide whether to relax the backoff.

        Inputs:
            belief: Belief at the time of the choice.
            move: Move that was taken.
            reward: Observed reward.
        Outputs:
            None.
        """
        if not self.backoff_active(belief.dominance) or self.relaxed:
            return
        if move.category in self.PROBE_CATEGORIES:
            self.push_rewards.append(reward)
        elif move.category in BACKOFF_CATEGORIES:
            self.soft_rewards.append(reward)
        if len(self.push_rewards) >= self.probes and self.soft_rewards:
            if np.mean(self.push_rewards) >= np.mean(self.soft_rewards):
                self.relaxed = True


class ThompsonPolicy(Policy):
    """Contextual bandit that samples corrections to the value model's scores.

    Inputs:
        value_model: Fitted value model.
        config: Controller settings.
        seed: Sampling seed.
        prior_variance: Prior variance of each correction weight.
        noise_variance: Assumed reward noise.
    Outputs:
        A policy that learns within one conversation.
    """

    def __init__(
        self,
        value_model: ValueModel,
        config: ControllerConfig,
        seed: int = 0,
        prior_variance: float = 0.05,
        noise_variance: float = 0.25,
    ) -> None:
        """Initialise one Bayesian linear regression per move.

        Inputs:
            value_model: Fitted value model.
            config: Controller settings.
            seed: Sampling seed.
            prior_variance: Prior variance of each correction weight.
            noise_variance: Assumed reward noise.
        Outputs:
            None.
        """
        super().__init__(value_model, config)
        self.rng = np.random.default_rng(seed)
        self.noise_variance = noise_variance
        size = FEATURE_COUNT + 1
        self.precision = {}
        self.weighted_sum = {}
        for move in ALL_MOVES:
            self.precision[move.category] = np.eye(size) / prior_variance
            self.weighted_sum[move.category] = np.zeros(size)

    def choose(self, belief: Belief, allowed: list[Move]) -> Move:
        """Sample a score for each allowed move and take the largest.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
        Outputs:
            The chosen move.
        """
        context = self._context(belief)
        samples = []
        for move in allowed:
            covariance = np.linalg.inv(self.precision[move.category])
            mean = covariance @ self.weighted_sum[move.category]
            weights = self.rng.multivariate_normal(mean, covariance)
            score = self.value_model.score(belief.mean, move)
            samples.append(score + float(weights @ context))
        return allowed[int(np.argmax(samples))]

    def update(self, belief: Belief, move: Move, reward: float) -> None:
        """Update the correction model of the move taken.

        Inputs:
            belief: Belief at the time of the choice.
            move: Move that was taken.
            reward: Observed reward.
        Outputs:
            None.
        """
        context = self._context(belief)
        residual = reward - self.value_model.score(belief.mean, move)
        self.precision[move.category] += (
            np.outer(context, context) / self.noise_variance
        )
        self.weighted_sum[move.category] += context * residual / self.noise_variance

    def _context(self, belief: Belief) -> np.ndarray:
        """Build the bandit context vector.

        Inputs:
            belief: Estimator belief.
        Outputs:
            Features with a leading bias term.
        """
        return np.concatenate([[1.0], state_features(belief.mean)])


class PlannerPolicy(Policy):
    """Model-predictive planner with a depth of two or three moves.

    Inputs:
        value_model: Fitted value model.
        config: Controller settings.
    Outputs:
        A policy.
    """

    def __init__(self, value_model: ValueModel, config: ControllerConfig) -> None:
        """Check the planning depth.

        Inputs:
            value_model: Fitted value model.
            config: Controller settings.
        Outputs:
            None.
        """
        super().__init__(value_model, config)
        if config.planner_depth not in (2, 3):
            raise ValueError("planner_depth must be 2 or 3")

    def choose(self, belief: Belief, allowed: list[Move]) -> Move:
        """Pick the first move of the best predicted sequence.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
        Outputs:
            The chosen move.
        """
        values = [
            self._sequence_value(belief.mean, move, self.config.planner_depth)
            for move in allowed
        ]
        return allowed[int(np.argmax(values))]

    def _sequence_value(self, state: np.ndarray, move: Move, depth: int) -> float:
        """Value a move plus the best continuation.

        Inputs:
            state: Predicted state before the move.
            move: Move to evaluate.
            depth: Moves remaining including this one.
        Outputs:
            Discounted score.
        """
        value = self.value_model.score(state, move)
        if depth == 1:
            return value
        following = self._transition(state, move)
        # The attack-efficiency backoff also applies to imagined future states.
        options = self.allowed_moves(following[DOMINANCE_INDEX])
        best = max(
            self._sequence_value(following, option, depth - 1) for option in options
        )
        return value + self.config.planner_discount * best

    def _transition(self, state: np.ndarray, move: Move) -> np.ndarray:
        """Predict the state that follows a move.

        Inputs:
            state: Current predicted state.
            move: Move taken.
        Outputs:
            Next predicted state.
        """
        gain, guard_delta = self.value_model.predict(state, move)
        following = state.copy()
        following[:GUARD_INDEX] += self.value_model.predict_pad_delta(state, move)
        following[GUARD_INDEX] = np.clip(following[GUARD_INDEX] + guard_delta, 0, 1)
        slots = following[FIRST_SLOT_INDEX:]
        following[FIRST_SLOT_INDEX:] = slots + gain * (1.0 - slots) / len(slots)
        return following


class RandomPolicy(Policy):
    """Ablation that ignores the estimator and value model when choosing.

    Inputs:
        value_model: Fitted value model, used only to annotate logs.
        config: Controller settings.
        seed: Sampling seed.
    Outputs:
        A policy.
    """

    def __init__(
        self, value_model: ValueModel, config: ControllerConfig, seed: int = 0
    ) -> None:
        """Create the random generator.

        Inputs:
            value_model: Fitted value model.
            config: Controller settings.
            seed: Sampling seed.
        Outputs:
            None.
        """
        super().__init__(value_model, config)
        self.rng = np.random.default_rng(seed)

    def backoff_active(self, dominance: float) -> bool:
        """Never apply the constraint, because no estimate is consulted.

        Inputs:
            dominance: Ignored.
        Outputs:
            Always False.
        """
        return False

    def choose(self, belief: Belief, allowed: list[Move]) -> Move:
        """Pick uniformly at random.

        Inputs:
            belief: Ignored.
            allowed: Moves permitted this turn.
        Outputs:
            The chosen move.
        """
        return allowed[int(self.rng.integers(len(allowed)))]


def make_policy(
    name: str, value_model: ValueModel, config: ControllerConfig, seed: int = 0
) -> Policy:
    """Construct a policy by name.

    Inputs:
        name: "greedy", "thompson", "planner" or "random".
        value_model: Fitted value model.
        config: Controller settings.
        seed: Seed for stochastic policies.
    Outputs:
        A new policy instance.
    """
    if name == "greedy":
        return GreedyGuardPolicy(value_model, config)
    if name == "probing":
        return ProbingGreedyPolicy(value_model, config)
    if name == "thompson":
        return ThompsonPolicy(value_model, config, seed=seed)
    if name == "planner":
        return PlannerPolicy(value_model, config)
    if name == "random":
        return RandomPolicy(value_model, config, seed=seed)
    raise ValueError(f"unknown policy: {name}")
