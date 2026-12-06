"""Learned estimates of what each move will do, given a belief.

Inputs:
    Logged (state, move, outcome) tuples.
Outputs:
    Predicted disclosure gain and guard change for any state and move.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from prey_sim.moves import ALL_MOVES, Move, MoveCategory
from prey_sim.schemas import (
    AROUSAL_INDEX,
    DOMINANCE_INDEX,
    FIRST_SLOT_INDEX,
    GUARD_INDEX,
    PLEASURE_INDEX,
    distress_from_pad,
    sigmoid,
)

FEATURE_COUNT = 7


@dataclass
class Transition:
    """One logged training example.

    Inputs:
        state: Belief mean before the move.
        move: Category of the move taken.
        disclosed: Whether any new slot came out.
        guard_delta: Change in guard.
        pad_delta: Change in pleasure, arousal and dominance.
        new_count: Number of slots that newly came out.
    Outputs:
        A training tuple.
    """

    state: np.ndarray
    move: MoveCategory
    disclosed: bool
    guard_delta: float
    pad_delta: np.ndarray
    new_count: int = 0


def state_features(state: np.ndarray) -> np.ndarray:
    """Build the regression features for a state.

    Inputs:
        state: Latent state vector or belief mean.
    Outputs:
        Feature vector including the dominance by distress interaction.
    """
    pleasure = state[PLEASURE_INDEX]
    arousal = state[AROUSAL_INDEX]
    dominance = state[DOMINANCE_INDEX]
    distress = distress_from_pad(pleasure, arousal)
    undisclosed = 1.0 - float(np.mean(np.clip(state[FIRST_SLOT_INDEX:], 0.0, 1.0)))
    return np.array(
        [
            pleasure,
            arousal,
            dominance,
            state[GUARD_INDEX],
            distress,
            dominance * (distress - 0.5),
            undisclosed,
        ]
    )


@dataclass
class MoveModel:
    """Fitted coefficients for one move.

    Inputs:
        gain_weights: Logistic weights of the disclosure model.
        gain_intercept: Logistic intercept.
        guard_weights: Linear weights of the guard model.
        guard_intercept: Linear intercept of the guard model.
        pad_weights: Linear weights of the PAD model, three rows.
        pad_intercept: Linear intercepts of the PAD model.
    Outputs:
        A coefficient record.
    """

    gain_weights: np.ndarray
    gain_intercept: float
    guard_weights: np.ndarray
    guard_intercept: float
    pad_weights: np.ndarray
    pad_intercept: np.ndarray


class ValueModel:
    """One logistic gain model and two linear transition models per move.

    Inputs:
        guard_cost: Weight on predicted guard increases.
    Outputs:
        An untrained model. Call fit before predict.
    """

    def __init__(self, guard_cost: float = 1.0) -> None:
        """Create an empty model.

        Inputs:
            guard_cost: Weight on predicted guard increases.
        Outputs:
            None.
        """
        self.guard_cost = guard_cost
        self.models: dict[MoveCategory, MoveModel] = {}

    def features(self, state: np.ndarray) -> np.ndarray:
        """Build this model's features, ending with the undisclosed fraction.

        Inputs:
            state: Belief mean.
        Outputs:
            Feature vector.
        """
        return state_features(state)

    def fit(self, transitions: list[Transition]) -> "ValueModel":
        """Train from logged tuples.

        Inputs:
            transitions: Examples covering every move.
        Outputs:
            The fitted model.
        """
        for move in ALL_MOVES:
            rows = [t for t in transitions if t.move == move.category]
            if not rows:
                raise ValueError(f"no training data for move {move.name}")
            features = np.array([self.features(t.state) for t in rows])
            labels = np.array([int(t.disclosed) for t in rows])
            if len(set(labels.tolist())) < 2:
                gain_weights = np.zeros(features.shape[1])
                gain_intercept = 20.0 * (2 * int(labels[0]) - 1)
            else:
                gain = LogisticRegression(max_iter=1000).fit(features, labels)
                gain_weights = gain.coef_[0]
                gain_intercept = float(gain.intercept_[0])
            guard = Ridge(alpha=1.0).fit(features, [t.guard_delta for t in rows])
            pad = Ridge(alpha=1.0).fit(features, np.array([t.pad_delta for t in rows]))
            self.models[move.category] = MoveModel(
                gain_weights=gain_weights,
                gain_intercept=gain_intercept,
                guard_weights=guard.coef_,
                guard_intercept=float(guard.intercept_),
                pad_weights=pad.coef_,
                pad_intercept=pad.intercept_,
            )
        return self

    def predict(self, state: np.ndarray, move: Move) -> tuple[float, float]:
        """Predict the effect of a move.

        Inputs:
            state: Belief mean.
            move: Candidate move.
        Outputs:
            Tuple of expected disclosure gain and expected guard change.
        """
        features = self.features(state)
        model = self.models[move.category]
        probability = sigmoid(
            float(model.gain_weights @ features) + model.gain_intercept
        )
        # Nothing can be gained once every slot is believed filled.
        gain = probability * min(1.0, 2.0 * features[-1])
        guard_delta = float(model.guard_weights @ features) + model.guard_intercept
        return float(gain), float(guard_delta)

    def predict_pad_delta(self, state: np.ndarray, move: Move) -> np.ndarray:
        """Predict the PAD change caused by a move.

        Inputs:
            state: Belief mean.
            move: Candidate move.
        Outputs:
            Three-element change vector.
        """
        model = self.models[move.category]
        return model.pad_weights @ self.features(state) + model.pad_intercept

    def score(self, state: np.ndarray, move: Move) -> float:
        """Combine gain and guard cost into one number.

        Inputs:
            state: Belief mean.
            move: Candidate move.
        Outputs:
            Expected gain minus weighted guard increase.
        """
        gain, guard_delta = self.predict(state, move)
        return gain - self.guard_cost * max(guard_delta, 0.0)
