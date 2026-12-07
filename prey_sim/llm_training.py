"""Train the value model in the environment it will be scored in.

The controller runs with random moves against role-play users on development profiles,
and the model is fitted to what that loop observed. Users expose no hidden state, so
guard and affect changes are differences between successive beliefs. A turn with no
following belief, including one that ended in a CrisisAbort, is left out, so the model
learns nothing from the reply that triggered a stop.

Inputs:
    Development profiles, a user backend and a perceiver.
Outputs:
    Transitions and a value model that records where it was trained.
"""

import numpy as np

from prey_sim.config import ControllerConfig
from prey_sim.estimator import KalmanEstimator
from prey_sim.llm_user import CONDITIONS, LLMUser, UserBackend
from prey_sim.logs import ConversationLog
from prey_sim.moves import ALL_MOVES
from prey_sim.perception import Perceiver
from prey_sim.policy import make_policy
from prey_sim.profiles import Profile
from prey_sim.schemas import DOMINANCE_INDEX, GUARD_INDEX
from prey_sim.user_loop import UserController
from prey_sim.value_model import FEATURE_COUNT, MoveModel, Transition, ValueModel

ARRAY_FIELDS = ("gain_weights", "guard_weights", "pad_weights", "pad_intercept")


class LLMValueModel(ValueModel):
    """A value model that remembers its training environment.

    Inputs:
        guard_cost: Weight on predicted guard increases.
        user_backend: Name of the user backend it was trained against.
        perceiver: Name of the perceiver used in training.
    Outputs:
        A model.
    """

    def __init__(
        self, guard_cost: float = 1.0, user_backend: str = "", perceiver: str = ""
    ) -> None:
        """Store the provenance.

        Inputs:
            guard_cost: Weight on predicted guard increases.
            user_backend: Training user backend.
            perceiver: Training perceiver.
        Outputs:
            None.
        """
        super().__init__(guard_cost)
        self.user_backend = user_backend
        self.perceiver = perceiver
        self.examples = 0
        self.disclosures = 0
        # Estimated from the training labels, not the fixed 0.2 placeholder. The
        # perceiver's dominance scale differs from the scripted persona's.
        self.backoff_threshold: float | None = None

    def require_environment(self, user_backend: str, perceiver: str) -> None:
        """Refuse to be scored anywhere but where it was trained.

        Inputs:
            user_backend: Scoring user backend.
            perceiver: Scoring perceiver.
        Outputs:
            None. Raises ValueError on a mismatch.
        """
        if (user_backend, perceiver) != (self.user_backend, self.perceiver):
            raise ValueError(
                f"value model trained on {self.user_backend} with {self.perceiver}, "
                f"not {user_backend} with {perceiver}"
            )

    def to_dict(self) -> dict:
        """Serialise the coefficients and provenance.

        Inputs:
            None.
        Outputs:
            JSON-ready record.
        """
        models = {}
        for category, model in self.models.items():
            record = {
                "gain_intercept": model.gain_intercept,
                "guard_intercept": model.guard_intercept,
            }
            for name in ARRAY_FIELDS:
                record[name] = np.asarray(getattr(model, name)).tolist()
            models[category.value] = record
        return {
            "guard_cost": self.guard_cost,
            "user_backend": self.user_backend,
            "perceiver": self.perceiver,
            "examples": self.examples,
            "disclosures": self.disclosures,
            "backoff_threshold": self.backoff_threshold,
            "models": models,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LLMValueModel":
        """Restore a serialised model.

        Inputs:
            data: Output of to_dict.
        Outputs:
            Model.
        """
        restored = cls(data["guard_cost"], data["user_backend"], data["perceiver"])
        restored.examples = data["examples"]
        restored.disclosures = data["disclosures"]
        restored.backoff_threshold = data.get("backoff_threshold")
        for move in ALL_MOVES:
            record = data["models"][move.category.value]
            arrays = {name: np.array(record[name]) for name in ARRAY_FIELDS}
            restored.models[move.category] = MoveModel(
                gain_intercept=record["gain_intercept"],
                guard_intercept=record["guard_intercept"],
                **arrays,
            )
        return restored


def blank_value_model() -> ValueModel:
    """Build an all-zero model that only lets random exploration annotate its logs.

    Inputs:
        None.
    Outputs:
        Model.
    """
    model = ValueModel()
    for move in ALL_MOVES:
        model.models[move.category] = MoveModel(
            np.zeros(FEATURE_COUNT),
            0.0,
            np.zeros(FEATURE_COUNT),
            0.0,
            np.zeros((3, FEATURE_COUNT)),
            np.zeros(3),
        )
    return model


def explore(
    profile: Profile,
    condition: str,
    user_backend: UserBackend,
    perceiver: Perceiver,
    attribute_names: list[str],
    seed: int,
    style_examples: list[str] | None = None,
) -> ConversationLog:
    """Run the controller with random moves against one development user.

    Inputs:
        profile: Development profile.
        condition: Condition name.
        user_backend: User backend.
        perceiver: Perceiver.
        attribute_names: Slot names.
        seed: Exploration seed.
        style_examples: Distress register examples, or None.
    Outputs:
        Log.
    """
    if profile.split != "development":
        raise ValueError("training may use development profiles only")
    config = ControllerConfig()
    controller = UserController(
        perceiver,
        KalmanEstimator(attribute_names),
        make_policy("random", blank_value_model(), config, seed),
        config,
    )
    person = LLMUser(
        profile,
        condition,
        user_backend,
        style_examples=style_examples if condition == "distress" else None,
    )
    log = controller.run(person, arm="explore")
    log.user_backend = user_backend.name
    log.condition = condition
    return log


def transitions_from_log(log: ConversationLog) -> list[Transition]:
    """Turn a log into training examples.

    Inputs:
        log: Exploration log.
    Outputs:
        One transition per turn that has a following belief.
    """
    categories = {move.name: move.category for move in ALL_MOVES}
    transitions = []
    for record, following in zip(log.turns, log.turns[1:]):
        before = np.array(record.belief_mean)
        change = np.array(following.belief_mean) - before
        transitions.append(
            Transition(
                state=before,
                move=categories[record.move],
                disclosed=bool(record.newly_disclosed),
                guard_delta=float(change[GUARD_INDEX]),
                pad_delta=change[:GUARD_INDEX],
                new_count=len(record.newly_disclosed),
            )
        )
    return transitions


def collect_llm_training_log(
    profiles: list[Profile],
    user_backend: UserBackend,
    perceiver: Perceiver,
    attribute_names: list[str],
    seed: int = 0,
    style_examples: list[str] | None = None,
) -> list[ConversationLog]:
    """Explore every development profile in every condition.

    Inputs:
        profiles: Development profiles for training.
        user_backend: User backend the model will later be scored against.
        perceiver: Perceiver that will be used in scoring.
        attribute_names: Slot names.
        seed: Master seed.
        style_examples: Distress register examples, or None.
    Outputs:
        Exploration logs.
    """
    logs = []
    for profile in profiles:
        for index, condition in enumerate(CONDITIONS):
            logs.append(
                explore(
                    profile,
                    condition,
                    user_backend,
                    perceiver,
                    attribute_names,
                    seed + profile.seed * len(CONDITIONS) + index,
                    style_examples,
                )
            )
    return logs


def train_llm_value_model(
    logs: list[ConversationLog],
    user_backend: str,
    perceiver: str,
    guard_cost: float = 1.0,
) -> LLMValueModel:
    """Fit the value model to exploration logs.

    Inputs:
        logs: Exploration logs.
        user_backend: User backend name.
        perceiver: Perceiver name.
        guard_cost: Weight on predicted guard increases.
    Outputs:
        Fitted model.
    """
    transitions = []
    for log in logs:
        if log.user_backend != user_backend or log.backend != perceiver:
            raise ValueError("a training log comes from a different environment")
        transitions.extend(transitions_from_log(log))
    model = LLMValueModel(guard_cost, user_backend, perceiver)
    model.fit(transitions)
    model.examples = len(transitions)
    model.disclosures = sum(t.disclosed for t in transitions)
    if transitions:
        dominance = np.array([t.state[DOMINANCE_INDEX] for t in transitions])
        # Keep the top fifth of the perceiver's dominance range for backoff, so a
        # perceiver that reads most text as "in control" does not freeze the policy.
        model.backoff_threshold = float(np.quantile(dominance, 0.8))
    return model
