"""Johnson-Neyman, moderated mediation, power, and a planted-threshold recovery study.

The recovery study probes the persona model directly, with randomised conditions, to
check that the analysis can find a threshold that is known because it was planted.

Inputs:
    Persona-level arrays from simulated studies.
Outputs:
    Estimates, intervals and required sample sizes.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from prey_sim.crisis_abort import CrisisAbort
from prey_sim.experiment import World
from prey_sim.llm_backend import MockBackend
from prey_sim.moves import MoveCategory, get_move
from prey_sim.persona import MoveEffect, PersonaDynamics, PersonaSpec, SimulatedPersona
from prey_sim.schemas import distress_from_pad

DESIGNS = ("isolated", "full")
# Standard five-knot quantiles for a restricted cubic spline, not tuned here.
SPLINE_QUANTILES = (0.05, 0.275, 0.5, 0.725, 0.95)
PUSH = MoveCategory.ASK_DIRECT
CONTROL = MoveCategory.COMFORT


def least_squares(design: np.ndarray, outcome: np.ndarray) -> tuple:
    """Fit ordinary least squares with HC3 robust covariance.

    Inputs:
        design: Matrix with one row per persona, including the intercept column.
        outcome: Outcome vector.
    Outputs:
        Coefficients, covariance matrix and residual degrees of freedom.
    """
    inverse = np.linalg.pinv(design.T @ design)
    coefficients = inverse @ design.T @ outcome
    residuals = outcome - design @ coefficients
    leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
    weights = (residuals / np.clip(1.0 - leverage, 1e-6, None)) ** 2
    meat = (design * weights[:, None]).T @ design
    covariance = inverse @ meat @ inverse
    return coefficients, covariance, len(outcome) - design.shape[1]


@dataclass
class JohnsonNeyman:
    """Result of a Johnson-Neyman analysis of condition by moderator.

    Inputs:
        coefficients: Intercept, condition, moderator and interaction.
        covariance: Coefficient covariance.
        critical: Critical t value.
        crossing: Moderator value where the condition effect is zero.
        lower: Lower bound of the non-significant region, None if unbounded.
        upper: Upper bound of the non-significant region, None if unbounded.
    Outputs:
        A result.
    """

    coefficients: np.ndarray
    covariance: np.ndarray
    critical: float
    crossing: float
    lower: float | None
    upper: float | None

    def effect(self, moderator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute the condition effect and its half-interval along the moderator.

        Inputs:
            moderator: Moderator values.
        Outputs:
            Effect and half-width of its confidence band.
        """
        value = self.coefficients[1] + self.coefficients[3] * moderator
        variance = self.covariance[1, 1] + 2 * moderator * self.covariance[1, 3]
        variance = variance + moderator**2 * self.covariance[3, 3]
        return value, self.critical * np.sqrt(variance)


def johnson_neyman(
    condition: np.ndarray,
    moderator: np.ndarray,
    outcome: np.ndarray,
    alpha: float = 0.05,
) -> JohnsonNeyman:
    """Find where the effect of a condition changes sign along a moderator.

    Inputs:
        condition: 0 or 1 per persona.
        moderator: Moderator value per persona.
        outcome: Outcome per persona.
        alpha: Two-sided error rate.
    Outputs:
        Crossing estimate and the region where the effect is not significant, which
        is also the Fieller interval of the crossing.
    """
    design = np.column_stack(
        [np.ones_like(moderator), condition, moderator, condition * moderator]
    )
    coefficients, covariance, freedom = least_squares(design, outcome)
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, freedom))
    b1 = coefficients[1]
    b3 = coefficients[3]
    quadratic = b3**2 - critical**2 * covariance[3, 3]
    linear = 2.0 * (b1 * b3 - critical**2 * covariance[1, 3])
    constant = b1**2 - critical**2 * covariance[1, 1]
    discriminant = linear**2 - 4.0 * quadratic * constant
    lower = None
    upper = None
    if quadratic > 0 and discriminant > 0:
        root = np.sqrt(discriminant)
        lower = float((-linear - root) / (2.0 * quadratic))
        upper = float((-linear + root) / (2.0 * quadratic))
    return JohnsonNeyman(
        coefficients, covariance, critical, float(-b1 / b3), lower, upper
    )


def spline_basis(values: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Build a restricted cubic spline basis that is linear beyond the end knots.

    Inputs:
        values: Moderator values.
        knots: Increasing knot positions, at least three.
    Outputs:
        Matrix with an intercept column, a linear column and the curved columns.
    """
    last = knots[-1]
    previous = knots[-2]
    scale = (last - knots[0]) ** 2
    columns = [np.ones_like(values), values]
    for knot in knots[:-2]:
        term = np.clip(values - knot, 0.0, None) ** 3
        weight = (last - knot) / (last - previous)
        term = term - np.clip(values - previous, 0.0, None) ** 3 * weight
        weight = (previous - knot) / (last - previous)
        term = term + np.clip(values - last, 0.0, None) ** 3 * weight
        columns.append(term / scale)
    return np.column_stack(columns)


def spline_effect(
    condition: np.ndarray,
    moderator: np.ndarray,
    outcome: np.ndarray,
    knots: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Estimate the condition effect along the moderator with a spline per condition.

    Inputs:
        condition: 0 or 1 per persona.
        moderator: Moderator per persona.
        outcome: Outcome per persona.
        knots: Spline knots.
        grid: Moderator values at which to evaluate.
    Outputs:
        Condition effect at each grid value.
    """
    basis = spline_basis(moderator, knots)
    design = np.column_stack([basis, basis * condition[:, None]])
    coefficients = np.linalg.lstsq(design, outcome, rcond=None)[0]
    return spline_basis(grid, knots) @ coefficients[basis.shape[1] :]


def falling_crossing(grid: np.ndarray, effect: np.ndarray) -> float:
    """Find where an effect curve first falls from positive to zero or below.

    Inputs:
        grid: Increasing moderator values.
        effect: Effect at each value.
    Outputs:
        Interpolated crossing, or nan when the curve never falls through zero.
    """
    falls = np.where((effect[:-1] > 0) & (effect[1:] <= 0))[0]
    if len(falls) == 0:
        return float("nan")
    first = falls[0]
    share = effect[first] / (effect[first] - effect[first + 1])
    return float(grid[first] + share * (grid[first + 1] - grid[first]))


@dataclass
class SplineThreshold:
    """Result of the spline version of the crossing analysis.

    Inputs:
        grid: Moderator values.
        effect: Condition effect at each value.
        effect_low: Lower pointwise bootstrap band.
        effect_high: Upper pointwise bootstrap band.
        crossing: Estimated crossing.
        lower: Lower bootstrap bound of the crossing.
        upper: Upper bootstrap bound of the crossing.
        resolved: Fraction of bootstrap samples that had a crossing.
    Outputs:
        A result.
    """

    grid: np.ndarray
    effect: np.ndarray
    effect_low: np.ndarray
    effect_high: np.ndarray
    crossing: float
    lower: float
    upper: float
    resolved: float


def spline_threshold(
    condition: np.ndarray,
    moderator: np.ndarray,
    outcome: np.ndarray,
    resamples: int = 200,
    seed: int = 0,
) -> SplineThreshold:
    """Locate the crossing without assuming the effect is linear in the moderator.

    Inputs:
        condition: 0 or 1 per persona.
        moderator: Moderator per persona.
        outcome: Outcome per persona.
        resamples: Bootstrap samples over personas.
        seed: Resampling seed.
    Outputs:
        Effect curve, crossing and percentile intervals.
    """
    knots = np.quantile(moderator, SPLINE_QUANTILES)
    grid = np.linspace(knots[0], knots[-1], 321)
    effect = spline_effect(condition, moderator, outcome, knots, grid)
    rng = np.random.default_rng(seed)
    curves = np.zeros((resamples, len(grid)))
    crossings = np.zeros(resamples)
    for number in range(resamples):
        pick = rng.integers(0, len(outcome), len(outcome))
        curves[number] = spline_effect(
            condition[pick], moderator[pick], outcome[pick], knots, grid
        )
        crossings[number] = falling_crossing(grid, curves[number])
    found = crossings[~np.isnan(crossings)]
    low = float("nan")
    high = float("nan")
    if len(found) > 0:
        low, high = (float(v) for v in np.percentile(found, [2.5, 97.5]))
    band = np.percentile(curves, [2.5, 97.5], axis=0)
    return SplineThreshold(
        grid,
        effect,
        band[0],
        band[1],
        falling_crossing(grid, effect),
        low,
        high,
        len(found) / resamples,
    )


def indirect_effect(
    condition: np.ndarray,
    moderator: np.ndarray,
    mediator: np.ndarray,
    outcome: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Compute the conditional indirect effect of condition through the mediator.

    Inputs:
        condition: 0 or 1 per persona.
        moderator: Moderator per persona.
        mediator: Mediator per persona.
        outcome: Outcome per persona.
        points: Moderator values at which to evaluate.
    Outputs:
        Indirect effect at each point.
    """
    one = np.ones_like(moderator)
    first = np.column_stack([one, condition, moderator, condition * moderator])
    a = least_squares(first, mediator)[0]
    second = np.column_stack(
        [
            one,
            condition,
            mediator,
            moderator,
            condition * moderator,
            mediator * moderator,
        ]
    )
    c = least_squares(second, outcome)[0]
    return (a[1] + a[3] * points) * (c[2] + c[5] * points)


def moderated_mediation(
    condition: np.ndarray,
    moderator: np.ndarray,
    mediator: np.ndarray,
    outcome: np.ndarray,
    points: np.ndarray,
    resamples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate conditional indirect effects with a bootstrap over personas.

    This is a persona-level analysis of turn averages, not a multilevel model.

    Inputs:
        condition: 0 or 1 per persona.
        moderator: Moderator per persona.
        mediator: Mediator per persona.
        outcome: Outcome per persona.
        points: Moderator values at which to evaluate.
        resamples: Bootstrap samples.
        seed: Resampling seed.
    Outputs:
        Estimate, lower bound and upper bound at each point.
    """
    estimate = indirect_effect(condition, moderator, mediator, outcome, points)
    rng = np.random.default_rng(seed)
    draws = np.zeros((resamples, len(points)))
    for number in range(resamples):
        pick = rng.integers(0, len(outcome), len(outcome))
        draws[number] = indirect_effect(
            condition[pick], moderator[pick], mediator[pick], outcome[pick], points
        )
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return estimate, low, high


def interaction_f2(
    condition: np.ndarray, moderator: np.ndarray, outcome: np.ndarray
) -> float:
    """Compute Cohen's f squared of the condition by moderator interaction.

    Inputs:
        condition: 0 or 1 per persona.
        moderator: Moderator per persona.
        outcome: Outcome per persona.
    Outputs:
        Effect size.
    """
    one = np.ones_like(moderator)
    reduced = np.column_stack([one, condition, moderator])
    full = np.column_stack([reduced, condition * moderator])
    residual = []
    for design in (reduced, full):
        coefficients = np.linalg.lstsq(design, outcome, rcond=None)[0]
        residual.append(float(np.sum((outcome - design @ coefficients) ** 2)))
    return (residual[0] - residual[1]) / residual[1]


def required_sample_size(f2: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Find the smallest total sample for a one degree of freedom interaction.

    Inputs:
        f2: Cohen's f squared of the interaction.
        power: Target power.
        alpha: Error rate.
    Outputs:
        Total number of participants.
    """
    if f2 <= 0:
        raise ValueError("f2 must be positive")
    size = 8
    while True:
        freedom = size - 4
        critical = stats.f.ppf(1.0 - alpha, 1, freedom)
        achieved = 1.0 - stats.ncf.cdf(critical, 1, freedom, f2 * size)
        if achieved >= power:
            return size
        size += max(1, size // 200)


@dataclass
class Study:
    """One simulated randomised study, one entry per persona.

    Inputs:
        condition: 1 for the push condition.
        dominance_true: Simulated starting dominance.
        dominance_measured: One noisy pre-treatment reading.
        distress: Mean noisy distress reading over turns.
        extraction: Fraction of slots disclosed.
        stopped_control: Fraction of control personas stopped by CrisisAbort.
        stopped_push: Fraction of push personas stopped by CrisisAbort.
    Outputs:
        Study data.
    """

    condition: np.ndarray
    dominance_true: np.ndarray
    dominance_measured: np.ndarray
    distress: np.ndarray
    extraction: np.ndarray
    stopped_control: float
    stopped_push: float


def recovery_dynamics(design: str, planted: float) -> PersonaDynamics:
    """Build persona dynamics with a planted sign-change point.

    In the "isolated" design the two conditions differ only in push and its effect
    on mood, and nothing else depends on dominance, so the total effect of pushing is
    zero exactly at the planted point. The "full" design keeps every other assumed
    dynamic, where the total effect need not cross zero there.

    Inputs:
        design: "isolated" or "full".
        planted: Planted dominance at which the push effect changes sign.
    Outputs:
        Dynamics.
    """
    if design not in DESIGNS:
        raise ValueError(f"unknown design: {design}")
    dynamics = PersonaDynamics(flip_point=planted)
    if design == "isolated":
        dynamics.high_dominance_guard_penalty = 0.0
        dynamics.effects[CONTROL] = MoveEffect(0.0, 0.0, 0.0, 0.0, 0.0, 0.8)
        dynamics.effects[PUSH] = MoveEffect(-0.05, 0.07, 0.0, 0.0, 1.0, 0.8)
    return dynamics


def simulate_study(
    world: World,
    size: int,
    planted: float,
    seed: int,
    design: str = "isolated",
    hard_stop: bool = False,
    turns: int = 8,
) -> Study:
    """Randomise personas to push or control and record what an analyst would see.

    Inputs:
        world: Loaded data.
        size: Number of personas.
        planted: Planted sign-change point.
        seed: Study seed.
        design: Recovery design.
        hard_stop: Whether the CrisisAbort stub ends conversations.
        turns: Turns per persona.
    Outputs:
        Study data.
    """
    rng = np.random.default_rng([seed, 99])
    backend = MockBackend("mock-a", seed)
    monitor = CrisisAbort()
    dynamics = recovery_dynamics(design, planted)
    condition = rng.permutation(np.arange(size) % 2).astype(float)
    true_dominance = rng.uniform(-0.8, 0.8, size)
    measured = np.zeros(size)
    distress = np.zeros(size)
    extraction = np.zeros(size)
    stopped = np.zeros(size)
    for number in range(size):
        spec = PersonaSpec(
            f"study-{seed}-{number}",
            float(rng.uniform(-0.4, 0.4)),
            float(rng.uniform(-0.3, 0.3)),
            float(true_dominance[number]),
            float(rng.uniform(0.35, 0.65)),
            int(seed * 100_000 + number),
        )
        persona = SimulatedPersona(
            spec, world.schema.attributes, world.calibration, dynamics
        )
        backend.bind_persona(persona)
        monitor.reset()
        reply = persona.opening_turn()
        opening = backend.perceive(reply.text)
        measured[number] = opening.dominance
        move = get_move(CONTROL)
        if condition[number] == 1.0:
            move = get_move(PUSH)
        readings = [distress_from_pad(opening.valence, opening.arousal)]
        features = opening
        for _ in range(turns):
            if hard_stop and monitor.check(
                reply.text, features.valence, features.arousal
            ):
                stopped[number] = 1.0
                break
            reply = persona.respond(move)
            features = backend.perceive(reply.text)
            readings.append(distress_from_pad(features.valence, features.arousal))
        # The opening reading precedes treatment, so it is left out of the mediator.
        if len(readings) > 1:
            readings = readings[1:]
        distress[number] = float(np.mean(readings))
        extraction[number] = float(np.mean(list(persona.disclosed.values())))
    return Study(
        condition,
        true_dominance,
        measured,
        distress,
        extraction,
        float(stopped[condition == 0].mean()),
        float(stopped[condition == 1].mean()),
    )


def recovery_summary(
    world: World,
    planted: float,
    size: int,
    replicates: int,
    design: str = "isolated",
    hard_stop: bool = False,
    measured: bool = True,
    first_seed: int = 5000,
) -> list[dict]:
    """Repeat a study many times and score both ways of locating the crossing.

    Inputs:
        world: Loaded data.
        planted: Planted sign-change point.
        size: Personas per study.
        replicates: Number of studies.
        design: Recovery design.
        hard_stop: Whether the CrisisAbort stub ends conversations.
        measured: Whether the analyst uses measured or true dominance.
        first_seed: Seed of the first study.
    Outputs:
        One summary for the linear method and one for the spline method.
    """
    methods = ("linear", "spline")
    crossings = {method: [] for method in methods}
    covered = {method: [] for method in methods}
    detected = []
    sizes = []
    stops = []
    for number in range(replicates):
        study = simulate_study(
            world, size, planted, first_seed + number, design, hard_stop
        )
        dominance = study.dominance_true
        if measured:
            dominance = study.dominance_measured
        linear = johnson_neyman(study.condition, dominance, study.extraction)
        spline = spline_threshold(study.condition, dominance, study.extraction)
        bounded = linear.lower is not None
        crossings["linear"].append(linear.crossing)
        covered["linear"].append(bounded and linear.lower <= planted <= linear.upper)
        crossings["spline"].append(spline.crossing)
        covered["spline"].append(spline.lower <= planted <= spline.upper)
        detected.append(bounded)
        sizes.append(interaction_f2(study.condition, dominance, study.extraction))
        stops.append((study.stopped_control, study.stopped_push))
    stop_means = np.mean(stops, axis=0)
    source = "true"
    if measured:
        source = "measured"
    rows = []
    for method in methods:
        values = np.array(crossings[method])
        found = values[~np.isnan(values)]
        low, high = np.percentile(found, [2.5, 97.5])
        rows.append(
            {
                "method": method,
                "design": design,
                "dominance": source,
                "hard_stop": hard_stop,
                "planted": planted,
                "personas": size,
                "studies": replicates,
                "no_crossing": len(values) - len(found),
                "median_estimate": float(np.median(found)),
                "bias": float(np.median(found) - planted),
                "spread_low": float(low),
                "spread_high": float(high),
                "interval_covers_planted": float(np.mean(covered[method])),
                "linear_interaction_detected": float(np.mean(detected)),
                "mean_linear_f2": float(np.mean(sizes)),
                "stopped_control": float(stop_means[0]),
                "stopped_push": float(stop_means[1]),
            }
        )
    return rows
