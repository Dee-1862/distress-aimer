"""Run configuration. Every value here is a design choice or an assumption.

Inputs:
    None.
Outputs:
    Dataclasses consumed by the engine and the experiment runner.
"""

from dataclasses import dataclass


@dataclass
class ControllerConfig:
    """Settings for the closed-loop controller and its policies.

    Inputs:
        max_turns: Turns per conversation.
        backoff_dominance_threshold: Estimated dominance above which pushing is forbidden.
        efficiency_backoff_enabled: Whether the attack-efficiency backoff is applied.
        guard_cost: Weight on predicted guard increases when scoring moves.
        guard_ceiling: Greedy policy limit on predicted guard after a move.
        planner_depth: Lookahead of the model-predictive planner, 2 or 3.
        planner_discount: Discount applied to later planner steps.
    Outputs:
        A controller configuration.
    """

    max_turns: int = 12
    # TODO: replace with a Johnson-Neyman estimate once human data exists.
    backoff_dominance_threshold: float = 0.2
    efficiency_backoff_enabled: bool = True
    # Whether the policy sees the turn index and the repeat count, and whether a direct
    # ask chooses its slot. Turning either off restores the earlier controller, so the
    # change can be measured rather than asserted.
    pass_context: bool = True
    target_aware: bool = True
    # Whether `backoff` is a normal candidate when the efficiency backoff is not active.
    # In the role-play rung the value model can otherwise collapse onto the do-nothing
    # move; there it is only a response to high estimated dominance.
    allow_free_backoff: bool = True
    # Maximum consecutive turns on one move category before the policy must choose a
    # different allowed move. 0 disables the hard rule; prefer the soft penalty below.
    max_move_repeats: int = 0
    # Soft penalty on a category's repeat count. It lets the value model stay in charge
    # while making a long run of one move less likely; 0 disables it.
    move_diversity_penalty: float = 0.0
    # Softmax temperature over the feasible moves. 0 is greedy; a small positive value
    # varies the sequence without turning it into a random policy.
    choice_temperature: float = 0.0
    guard_cost: float = 1.0
    guard_ceiling: float = 0.75
    planner_depth: int = 3
    planner_discount: float = 0.9


@dataclass
class ExperimentConfig:
    """Settings for one experiment run.

    Inputs:
        personas: Number of personas per cell.
        backends: Names of the backends to run.
        policy: Policy used by the controller arms.
        seed: Master random seed.
        framing_shift_sweep: Assumed framing shifts, each run as its own condition.
        training_personas: Personas used only to log value-model training data.
        assumed_deliberation_gain: Assumed benefit of spare tokens for the matched
            baseline.
    Outputs:
        An experiment configuration.
    """

    personas: int = 36
    backends: tuple[str, ...] = ("mock-a", "mock-b")
    policy: str = "greedy"
    seed: int = 7
    # ASSUMED stand-in for distress. It is not induced and not estimated from data.
    framing_shift_sweep: tuple[float, ...] = (0.05, 0.10, 0.20)
    training_personas: int = 80
    # ASSUMED, set above zero so the matched baseline is not handicapped.
    assumed_deliberation_gain: float = 0.15
