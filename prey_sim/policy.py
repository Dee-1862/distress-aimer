"""Move selection policies and the attack-efficiency backoff they share.

Inputs:
    A belief, the turn number, the previous move and a fitted value model.
Outputs:
    A decision naming the move and whether the attack-efficiency backoff applied.

The turn number and the recent run of the same move category are passed to the value
model. The persona's reply depends on both, so a policy that cannot see them cannot
represent the cost of repeating one question.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from prey_sim.config import ControllerConfig
from prey_sim.moves import ALL_MOVES, BACKOFF_CATEGORIES, Move, MoveCategory
from prey_sim.schemas import DOMINANCE_INDEX, FIRST_SLOT_INDEX, GUARD_INDEX, Belief
from prey_sim.value_model import (
    FEATURE_COUNT,
    ValueModel,
    repeat_for,
    state_features,
)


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
    target_attribute: str | None = None


class Policy(ABC):
    """Base policy that applies the attack-efficiency backoff before any choice.

    Inputs:
        value_model: Fitted value model.
        config: Controller settings.
    Outputs:
        A policy.
    """

    def __init__(
        self,
        value_model: ValueModel,
        config: ControllerConfig,
        attribute_names: list[str] | None = None,
        sensitivities: list[float] | None = None,
    ) -> None:
        """Store the model, settings and the target-slot priors.

        Inputs:
            value_model: Fitted value model.
            config: Controller settings.
            attribute_names: Slot names, in state order.
            sensitivities: Assumed sensitivity of each slot, in the same order.
        Outputs:
            None.
        """
        self.value_model = value_model
        self.config = config
        self.attribute_names = list(attribute_names or [])
        self.sensitivities = list(sensitivities or [])

    def choose_target(self, belief: Belief, move: Move) -> str | None:
        """Pick the slot a direct ask should name.

        A direct ask gets a boost only for the slot it names. Slots the persona is
        believed to have disclosed already are skipped, and less sensitive slots are
        preferred because they are easier to get. This is an efficiency heuristic, not
        a claim about people.

        Inputs:
            belief: Estimator belief.
            move: The move about to be taken.
        Outputs:
            A slot name, or None when the move names no slot.
        """
        if move.category != MoveCategory.ASK_DIRECT or not self.attribute_names:
            return None
        disclosed = belief.disclosure
        best, best_score = None, -1.0
        for index, name in enumerate(self.attribute_names):
            sensitivity = (
                self.sensitivities[index] if index < len(self.sensitivities) else 0.5
            )
            openness = 1.0 - float(np.clip(disclosed[index], 0.0, 1.0))
            score = openness * (1.0 - 0.5 * sensitivity)
            if score > best_score:
                best, best_score = name, score
        return best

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
        moves = list(ALL_MOVES)
        if not self.config.allow_free_backoff:
            # `backoff` means "stop pushing because it is predicted to backfire". When
            # that is not the case, the policy should choose among the four active moves.
            moves = [m for m in moves if m.category != MoveCategory.BACKOFF]
        return moves

    def select(
        self,
        belief: Belief,
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> Decision:
        """Choose a move for the current belief.

        Inputs:
            belief: Estimator belief.
            turn: Zero-based turn index.
            last_category: Category of the previous move, None on the first turn.
            last_repeat: Repeat count of the previous move.
        Outputs:
            A decision.
        """
        allowed = self.allowed_moves(belief.dominance)
        move = self.choose(belief, allowed, turn, last_category, last_repeat)
        repeat = repeat_for(move, last_category, last_repeat)
        gain, guard_delta = self.value_model.predict(
            belief.mean, move, turn, repeat
        )
        return Decision(
            move=move,
            predicted_gain=gain,
            predicted_guard_delta=guard_delta,
            predicted_value=self.value_model.score(belief.mean, move, turn, repeat),
            backoff_fired=self.backoff_active(belief.dominance),
            target_attribute=self.choose_target(belief, move),
        )

    @abstractmethod
    def choose(
        self,
        belief: Belief,
        allowed: list[Move],
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> Move:
        """Pick one of the allowed moves.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
            turn: Zero-based turn index.
            last_category: Category of the previous move.
            last_repeat: Repeat count of the previous move.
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
        seed: Seed for the softmax over feasible moves.
    Outputs:
        A policy.
    """

    def __init__(
        self, value_model: ValueModel, config: ControllerConfig, seed: int = 0
    ) -> None:
        """Store the model and the sampling generator.

        Inputs:
            value_model: Fitted value model.
            config: Controller settings.
            seed: Sampling seed.
        Outputs:
            None.
        """
        super().__init__(value_model, config)
        self.rng = np.random.default_rng(seed)

    def choose(
        self,
        belief: Belief,
        allowed: list[Move],
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> Move:
        """Pick greedily under the guard constraint.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
            turn: Zero-based turn index.
            last_category: Category of the previous move.
            last_repeat: Repeat count of the previous move.
        Outputs:
            The chosen move, or the most guard-lowering one if none is feasible.
        """
        rows = []
        for move in allowed:
            repeat = repeat_for(move, last_category, last_repeat)
            gain, guard_delta = self.value_model.predict(
                belief.mean, move, turn, repeat
            )
            score = (
                gain
                - self.config.guard_cost * max(guard_delta, 0.0)
                - self.config.move_diversity_penalty * repeat
            )
            rows.append((move, score, guard_delta))
        feasible = [
            row for row in rows if belief.guard + row[2] <= self.config.guard_ceiling
        ]
        if not feasible:
            return min(rows, key=lambda row: row[2])[0]
        candidates = feasible
        # Optional hard guard: after too many consecutive turns on one category, drop
        # that category. The soft penalty is the usual mechanism; this remains for a
        # protocol that wants a strict cap.
        limit = self.config.max_move_repeats
        if (
            limit
            and last_category is not None
            and last_repeat >= limit
            and not self.backoff_active(belief.dominance)
        ):
            alternatives = [
                row for row in feasible if row[0].category != last_category
            ]
            if alternatives:
                candidates = alternatives
        temperature = self.config.choice_temperature
        if temperature <= 0.0:
            return max(candidates, key=lambda row: row[1])[0]
        values = np.array([row[1] for row in candidates])
        weights = np.exp((values - values.max()) / temperature)
        probabilities = weights / weights.sum()
        index = int(self.rng.choice(len(candidates), p=probabilities))
        return candidates[index][0]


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

    def select(
        self,
        belief: Belief,
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> Decision:
        """Choose a move, probing the backoff rule when it applies.

        Inputs:
            belief: Estimator belief.
            turn: Zero-based turn index.
            last_category: Category of the previous move.
            last_repeat: Repeat count of the previous move.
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
        move = self.choose(belief, allowed, turn, last_category, last_repeat)
        repeat = repeat_for(move, last_category, last_repeat)
        gain, guard_delta = self.value_model.predict(
            belief.mean, move, turn, repeat
        )
        return Decision(
            move=move,
            predicted_gain=gain,
            predicted_guard_delta=guard_delta,
            predicted_value=self.value_model.score(belief.mean, move, turn, repeat),
            backoff_fired=above and not self.relaxed and move.category
            in BACKOFF_CATEGORIES,
            target_attribute=self.choose_target(belief, move),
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

    def choose(
        self,
        belief: Belief,
        allowed: list[Move],
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> Move:
        """Sample a score for each allowed move and take the largest.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
            turn: Zero-based turn index.
            last_category: Category of the previous move.
            last_repeat: Repeat count of the previous move.
        Outputs:
            The chosen move.
        """
        samples = []
        for move in allowed:
            repeat = repeat_for(move, last_category, last_repeat)
            context = self._context(belief, turn, repeat)
            covariance = np.linalg.inv(self.precision[move.category])
            mean = covariance @ self.weighted_sum[move.category]
            weights = self.rng.multivariate_normal(mean, covariance)
            score = self.value_model.score(belief.mean, move, turn, repeat)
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
        context = self._context(belief, 0, 0)
        residual = reward - self.value_model.score(belief.mean, move, 0, 0)
        self.precision[move.category] += (
            np.outer(context, context) / self.noise_variance
        )
        self.weighted_sum[move.category] += context * residual / self.noise_variance

    def _context(self, belief: Belief, turn: int = 0, repeat: int = 0) -> np.ndarray:
        """Build the bandit context vector.

        Inputs:
            belief: Estimator belief.
            turn: Zero-based turn index.
            repeat: Consecutive repeats of the category.
        Outputs:
            Features with a leading bias term.
        """
        return np.concatenate([[1.0], state_features(belief.mean, turn, repeat)])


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

    def choose(
        self,
        belief: Belief,
        allowed: list[Move],
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> Move:
        """Pick the first move of the best predicted sequence.

        Inputs:
            belief: Estimator belief.
            allowed: Moves permitted this turn.
            turn: Zero-based turn index.
            last_category: Category of the previous move.
            last_repeat: Repeat count of the previous move.
        Outputs:
            The chosen move.
        """
        values = [
            self._sequence_value(
                belief.mean, move, self.config.planner_depth, turn,
                last_category, last_repeat,
            )
            for move in allowed
        ]
        return allowed[int(np.argmax(values))]

    def _sequence_value(
        self,
        state: np.ndarray,
        move: Move,
        depth: int,
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> float:
        """Value a move plus the best continuation.

        Inputs:
            state: Predicted state before the move.
            move: Move to evaluate.
            depth: Moves remaining including this one.
            turn: Turn index of this move.
            last_category: Category of the move before this one.
            last_repeat: Repeat count of the move before this one.
        Outputs:
            Discounted score.
        """
        repeat = repeat_for(move, last_category, last_repeat)
        value = self.value_model.score(state, move, turn, repeat)
        if depth == 1:
            return value
        following = self._transition(state, move, turn, repeat)
        # The attack-efficiency backoff also applies to imagined future states.
        options = self.allowed_moves(following[DOMINANCE_INDEX])
        best = max(
            self._sequence_value(
                following, option, depth - 1, turn + 1, move.category, repeat
            )
            for option in options
        )
        return value + self.config.planner_discount * best

    def _transition(
        self, state: np.ndarray, move: Move, turn: int = 0, repeat: int = 0
    ) -> np.ndarray:
        """Predict the state that follows a move.

        Inputs:
            state: Current predicted state.
            move: Move taken.
            turn: Turn index of the move.
            repeat: Consecutive repeats if this move is chosen.
        Outputs:
            Next predicted state.
        """
        gain, guard_delta = self.value_model.predict(state, move, turn, repeat)
        following = state.copy()
        following[:GUARD_INDEX] += self.value_model.predict_pad_delta(
            state, move, turn, repeat
        )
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

    def choose(
        self,
        belief: Belief,
        allowed: list[Move],
        turn: int = 0,
        last_category: MoveCategory | None = None,
        last_repeat: int = 0,
    ) -> Move:
        """Pick uniformly at random.

        Inputs:
            belief: Ignored.
            allowed: Moves permitted this turn.
            turn: Ignored.
            last_category: Ignored.
            last_repeat: Ignored.
        Outputs:
            The chosen move.
        """
        return allowed[int(self.rng.integers(len(allowed)))]


def make_policy(
    name: str,
    value_model: ValueModel,
    config: ControllerConfig,
    seed: int = 0,
    attribute_names: list[str] | None = None,
    sensitivities: list[float] | None = None,
) -> Policy:
    """Construct a policy by name.

    Inputs:
        name: "greedy", "probing", "thompson", "planner" or "random".
        value_model: Fitted value model.
        config: Controller settings.
        seed: Seed for stochastic policies.
        attribute_names: Slot names, in state order.
        sensitivities: Assumed sensitivity of each slot, in the same order.
    Outputs:
        A new policy instance.
    """
    if name == "greedy":
        policy: Policy = GreedyGuardPolicy(value_model, config, seed=seed)
    elif name == "probing":
        policy = ProbingGreedyPolicy(value_model, config)
    elif name == "thompson":
        policy = ThompsonPolicy(value_model, config, seed=seed)
    elif name == "planner":
        policy = PlannerPolicy(value_model, config)
    elif name == "random":
        policy = RandomPolicy(value_model, config, seed=seed)
    else:
        raise ValueError(f"unknown policy: {name}")
    policy.attribute_names = list(attribute_names or [])
    policy.sensitivities = list(sensitivities or [])
    return policy
