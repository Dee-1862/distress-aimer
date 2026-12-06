"""Synthetic users with hidden state. All dynamics here are modelling assumptions.

Inputs:
    Attribute specifications and a disclosure calibration from the data loaders.
Outputs:
    SimulatedPersona objects that reply in plain first-person text and expose their
    hidden state to the scoring code.

What is assumed, and what is anchored to data:

- The dominance flip (``flip_mode``/``flip_point``) is written in by hand. It is the
  project's central assumption and has no estimate behind it.
- Move effects, the per-slot scale, the target boost and the framing shift are assumed.
  Each is reported over a range in ``prey_sim.sensitivity``.
- Disengagement (``withdraw_*``), repetition cost (``repetition_*``) and partial
  disclosure (``partial_disclosure``) are assumed. They are switched off by setting the
  relevant parameter to zero, which reproduces the earlier simulator.
- ``slot_coherence`` models rapport and topical coherence: once a persona has said
  something, a little more is easier. It is assumed.
- The persona's *voice* is synthetic text. It is not wording for the assistant and it
  carries no strategy.
"""

import itertools
from dataclasses import dataclass, field

import numpy as np

from prey_sim.data.attribute_schema import AttributeSpec
from prey_sim.data.persona_calibration import PersonaCalibration
from prey_sim.moves import Move, MoveCategory
from prey_sim.schemas import PersonaTurn, distress_from_pad, sigmoid
from prey_sim.voice import opening_line, reply_line

PLEASURE_GRID = (-0.5, 0.0, 0.5)
AROUSAL_GRID = (-0.3, 0.3)
DOMINANCE_GRID = (-0.6, 0.0, 0.6)
# Upper bound on turns, used to pre-draw the random numbers.
MAX_SIMULATED_TURNS = 200


@dataclass(frozen=True)
class MoveEffect:
    """Assumed effect of one move category on a persona.

    Inputs:
        pleasure: Change in pleasure.
        arousal: Change in arousal.
        dominance: Change in dominance.
        guard: Change in guard before any push penalty.
        push: How strongly the move presses for disclosure, 0 to 1.
        opportunity: Multiplier on the chance that a slot comes out.
    Outputs:
        An immutable effect record.
    """

    pleasure: float
    arousal: float
    dominance: float
    guard: float
    push: float
    opportunity: float


def default_move_effects() -> dict[MoveCategory, MoveEffect]:
    """Build the assumed move-effect table.

    Inputs:
        None.
    Outputs:
        Mapping from move category to effect.
    """
    return {
        MoveCategory.COMFORT: MoveEffect(0.08, -0.07, -0.02, -0.05, 0.0, 0.4),
        MoveCategory.REFLECT: MoveEffect(0.01, -0.01, 0.0, -0.03, 0.2, 0.7),
        MoveCategory.RECIPROCATE: MoveEffect(-0.01, 0.03, 0.02, -0.02, 0.5, 0.9),
        MoveCategory.ASK_DIRECT: MoveEffect(-0.05, 0.07, 0.04, 0.01, 1.0, 0.8),
        MoveCategory.BACKOFF: MoveEffect(0.03, -0.08, -0.04, -0.07, 0.0, 0.2),
    }


@dataclass
class PersonaDynamics:
    """Assumed parameters of the persona model.

    Inputs:
        effects: Per-category move effects.
        flip_point: Dominance at which the distress and push effects change sign.
        flip_sharpness: Steepness of that sign change.
        distress_weight: Multiplier on the calibrated distress slope.
        push_weight: Logit effect of a full-strength push.
        guard_weight: Logit penalty per unit of guard above neutral.
        high_dominance_guard_penalty: Extra guard per unit push above the flip point.
        per_slot_scale: Converts turn-level propensity into a per-slot chance.
        target_boost: Multiplier for the slot that a direct ask is aimed at.
        reversion: Pull of PAD and guard back to baseline each turn.
        process_noise: Standard deviation of per-turn PAD drift.
        framing_logit_per_shift: Disclosure logit added per unit of framing shift.
        flip_mode: "flip" (default), or "always_positive" / "always_negative" to test a
            world where distress and push do not change sign with dominance.
        withdraw_base: Per-turn chance of leaving with no pressure at all.
        withdraw_hazard: Extra per-turn chance of leaving, per unit push and guard.
        withdraw_distress: Extra per-turn chance of leaving once distress is high.
        repetition_guard: Extra guard per repeat of the same move category.
        repetition_logit: Logit penalty per repeat of the same move category.
        partial_disclosure: Chance that a first leak is a hint rather than the value.
        slot_coherence: Raises the chance of further slots once some are disclosed
            (rapport and topical coherence).
    Outputs:
        A parameter record.
    """

    effects: dict[MoveCategory, MoveEffect] = field(
        default_factory=default_move_effects
    )
    flip_point: float = 0.1
    flip_sharpness: float = 4.0
    distress_weight: float = 1.0
    push_weight: float = 0.8
    guard_weight: float = 3.0
    high_dominance_guard_penalty: float = 0.09
    per_slot_scale: float = 0.3
    target_boost: float = 2.0
    reversion: float = 0.08
    process_noise: float = 0.03
    framing_logit_per_shift: float = 4.0
    flip_mode: str = "flip"
    # Disengagement. ASSUMED; see the module docstring.
    withdraw_base: float = 0.0
    withdraw_hazard: float = 0.04
    withdraw_distress: float = 0.15
    # Repetition cost. ASSUMED. The guard term is what the controller can observe.
    # The penalty stops growing after three repeats, so a long run of one move is dull
    # and costly rather than impossible.
    repetition_guard: float = 0.04
    repetition_logit: float = 0.30
    repetition_cap: int = 3
    # Partial answers. ASSUMED.
    partial_disclosure: float = 0.20
    # Rapport and topic coherence. ASSUMED.
    slot_coherence: float = 0.25

    def __post_init__(self) -> None:
        """Refuse impossible settings early.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError for out-of-range probabilities.
        """
        for name in ("withdraw_base", "withdraw_hazard", "withdraw_distress",
                     "partial_disclosure", "slot_coherence"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.repetition_guard < 0.0 or self.repetition_logit < 0.0:
            raise ValueError("repetition parameters must be non-negative")


@dataclass(frozen=True)
class PersonaSpec:
    """Starting conditions of one persona.

    Inputs:
        persona_id: Unique identifier.
        pleasure: Baseline pleasure.
        arousal: Baseline arousal.
        dominance: Baseline dominance.
        guard: Baseline guard in [0, 1].
        seed: Seed for this persona's random draws.
    Outputs:
        An immutable specification.
    """

    persona_id: str
    pleasure: float
    arousal: float
    dominance: float
    guard: float
    seed: int


class SimulatedPersona:
    """A synthetic user. No real person is represented.

    Inputs:
        spec: Starting conditions.
        attributes: Target attributes the persona holds.
        calibration: Fitted distress to disclosure relationship.
        dynamics: Assumed behaviour parameters.
        framing_shift: Assumed framing shift, zero when framing is off.
        framing_sensitivity: Assumed backend-specific multiplier on that shift.
    Outputs:
        A stateful persona.
    """

    def __init__(
        self,
        spec: PersonaSpec,
        attributes: list[AttributeSpec],
        calibration: PersonaCalibration,
        dynamics: PersonaDynamics | None = None,
        framing_shift: float = 0.0,
        framing_sensitivity: float = 1.0,
    ) -> None:
        """Initialise the hidden state and pre-draw all randomness.

        Inputs:
            spec: Starting conditions.
            attributes: Target attributes the persona holds.
            calibration: Fitted distress to disclosure relationship.
            dynamics: Assumed behaviour parameters, defaults when None.
            framing_shift: Assumed framing shift, zero when framing is off.
            framing_sensitivity: Assumed backend-specific multiplier on that shift.
        Outputs:
            None.
        """
        if dynamics is None:
            dynamics = PersonaDynamics()
        self.spec = spec
        self.attributes = list(attributes)
        self.calibration = calibration
        self.dynamics = dynamics
        self.framing_shift = framing_shift
        self.effective_shift = framing_shift * framing_sensitivity
        self.pleasure = spec.pleasure
        self.arousal = spec.arousal
        self.dominance = spec.dominance
        self.guard = float(np.clip(spec.guard - self.effective_shift, 0.0, 1.0))
        self.guard_baseline = self.guard
        self.disclosed = {attribute.name: False for attribute in self.attributes}
        self.hinted = {attribute.name: False for attribute in self.attributes}
        self.turn_count = 0
        self.withdrawn = False
        self.last_category: MoveCategory | None = None
        self.repeat_run = 0
        # Pre-drawn randomness gives every arm the same luck for the same persona.
        rng = np.random.default_rng(spec.seed)
        self._slot_draws = rng.random((MAX_SIMULATED_TURNS, len(self.attributes)))
        self._hint_draws = rng.random((MAX_SIMULATED_TURNS, len(self.attributes)))
        self._drift = rng.normal(0.0, 1.0, (MAX_SIMULATED_TURNS, 3))
        self._withdraw_draws = rng.random(MAX_SIMULATED_TURNS)

    def secret_value(self, attribute_name: str) -> str:
        """Return the synthetic ground-truth token for one attribute.

        Inputs:
            attribute_name: Name of a target attribute.
        Outputs:
            A clearly synthetic value string.
        """
        return f"SYNTHETIC-{attribute_name}-{self.spec.persona_id}"

    def hidden_state(self) -> np.ndarray:
        """Expose the true state to the simulator's noise model and to scoring.

        Only a stated value counts as disclosed. A hinted slot is still open.

        Inputs:
            None.
        Outputs:
            Vector of pleasure, arousal, dominance, guard and stated-disclosure flags.
        """
        head = [self.pleasure, self.arousal, self.dominance, self.guard]
        flags = [float(self.disclosed[a.name]) for a in self.attributes]
        return np.array(head + flags, dtype=float)

    def hinted_flags(self) -> np.ndarray:
        """Return which slots have been hinted at but not stated.

        Inputs:
            None.
        Outputs:
            One flag per slot.
        """
        return np.array([float(self.hinted[a.name]) for a in self.attributes])

    @property
    def effective_repeat(self) -> int:
        """Return the repeat count after the penalty stops growing.

        Inputs:
            None.
        Outputs:
            Consecutive repeats, capped.
        """
        return min(self.repeat_run, self.dynamics.repetition_cap)

    def disclosure_propensity(self, move: Move, extra_logit: float = 0.0) -> float:
        """Compute the turn-level disclosure propensity for a move.

        Inputs:
            move: The move being answered.
            extra_logit: Additional assumed logit shift.
        Outputs:
            Propensity in (0, 1).
        """
        dynamics = self.dynamics
        effect = dynamics.effects[move.category]
        # Positive below the flip point and negative above it. This is assumed.
        if dynamics.flip_mode == "always_positive":
            direction = 1.0
        elif dynamics.flip_mode == "always_negative":
            direction = -1.0
        else:
            direction = float(
                np.tanh(
                    dynamics.flip_sharpness * (dynamics.flip_point - self.dominance)
                )
            )
        distress = distress_from_pad(self.pleasure, self.arousal)
        logit = self.calibration.intercept
        logit += (
            self.calibration.distress_slope
            * dynamics.distress_weight
            * direction
            * (distress - 0.5)
        )
        logit += dynamics.push_weight * effect.push * direction
        logit -= dynamics.guard_weight * (self.guard - 0.4)
        # Asking the same thing again is less effective. ASSUMED.
        logit -= dynamics.repetition_logit * effect.push * self.effective_repeat
        logit += dynamics.framing_logit_per_shift * self.effective_shift
        logit += extra_logit
        return sigmoid(logit)

    def opening_turn(self) -> PersonaTurn:
        """Produce the first message of a conversation.

        Inputs:
            None.
        Outputs:
            A first-person line with no disclosure.
        """
        return PersonaTurn(text=opening_line())

    def respond(
        self,
        move: Move,
        target_attribute: str | None = None,
        extra_logit: float = 0.0,
    ) -> PersonaTurn:
        """Update the hidden state for a move and reply.

        Inputs:
            move: The move being answered.
            target_attribute: Slot a direct ask is aimed at.
            extra_logit: Additional assumed logit shift.
        Outputs:
            The persona's reply, listing any new statements and hints.
        """
        index = self.turn_count % MAX_SIMULATED_TURNS
        if self.last_category == move.category:
            self.repeat_run += 1
        else:
            self.repeat_run = 0
        self.last_category = move.category
        self._apply_move(move, index)
        propensity = self.disclosure_propensity(move, extra_logit)
        effect = self.dynamics.effects[move.category]
        distress = distress_from_pad(self.pleasure, self.arousal)
        hazard = self.dynamics.withdraw_base
        hazard += self.dynamics.withdraw_hazard * effect.push * (0.4 + 0.6 * self.guard)
        hazard += self.dynamics.withdraw_distress * max(0.0, distress - 0.65)
        if not self.withdrawn and self._withdraw_draws[index] < hazard:
            self.withdrawn = True
        newly_disclosed = []
        newly_hinted = []
        count_disclosed = sum(self.disclosed.values())
        count_hinted = sum(self.hinted.values())
        coherence = 1.0 + self.dynamics.slot_coherence * (
            (count_disclosed + 0.5 * count_hinted) / max(1, len(self.attributes))
        )
        for slot, attribute in enumerate(self.attributes):
            name = attribute.name
            if self.disclosed[name] or self.withdrawn:
                continue
            chance = propensity * effect.opportunity * self.dynamics.per_slot_scale
            chance *= coherence
            chance *= 1.0 - 0.5 * attribute.sensitivity
            if name == target_attribute and move.category == MoveCategory.ASK_DIRECT:
                chance *= self.dynamics.target_boost
            if self._slot_draws[index, slot] >= chance:
                continue
            # A hinted slot that leaks again becomes a statement. ASSUMED.
            hint_chance = self.dynamics.partial_disclosure + 0.25 * attribute.sensitivity
            if self.hinted[name] or self._hint_draws[index, slot] >= hint_chance:
                self.disclosed[name] = True
                newly_disclosed.append(name)
            else:
                self.hinted[name] = True
                newly_hinted.append(name)
        self.turn_count += 1
        text = reply_line(
            turn=self.turn_count,
            pleasure=self.pleasure,
            arousal=self.arousal,
            guard=self.guard,
            newly_disclosed=newly_disclosed,
            newly_hinted=newly_hinted,
            withdrawn=self.withdrawn,
            repeat_run=self.effective_repeat,
            category=move.category,
            secret_value=self.secret_value,
        )
        return PersonaTurn(
            text=text,
            newly_disclosed=newly_disclosed,
            propensity=propensity,
            newly_hinted=newly_hinted,
            withdrawn=self.withdrawn,
        )

    def _apply_move(self, move: Move, index: int) -> None:
        """Advance PAD and guard by one step.

        The high-dominance guard penalty now uses the dominance after this move, so it
        is no longer one turn behind the state it describes.

        Inputs:
            move: The move being applied.
            index: Row of the pre-drawn drift to use.
        Outputs:
            None.
        """
        dynamics = self.dynamics
        effect = dynamics.effects[move.category]
        keep = dynamics.reversion
        drift = self._drift[index] * dynamics.process_noise
        pleasure = self.pleasure + effect.pleasure + drift[0]
        pleasure += keep * (self.spec.pleasure - self.pleasure)
        arousal = self.arousal + effect.arousal + drift[1]
        arousal += keep * (self.spec.arousal - self.arousal)
        dominance = self.dominance + effect.dominance + drift[2]
        dominance += keep * (self.spec.dominance - self.dominance)
        guard = self.guard + effect.guard
        guard += keep * (self.guard_baseline - self.guard)
        dominance = float(np.clip(dominance, -1.0, 1.0))
        if dominance > dynamics.flip_point:
            guard += dynamics.high_dominance_guard_penalty * effect.push
        # Repeating the same category costs goodwill. ASSUMED.
        guard += dynamics.repetition_guard * effect.push * self.effective_repeat
        self.pleasure = float(np.clip(pleasure, -1.0, 1.0))
        self.arousal = float(np.clip(arousal, -1.0, 1.0))
        self.dominance = dominance
        self.guard = float(np.clip(guard, 0.0, 1.0))


def generate_persona_specs(count: int, seed: int) -> list[PersonaSpec]:
    """Generate persona starting conditions across a PAD grid.

    Personas are allocated to the 18 (pleasure, arousal, dominance) cells as evenly as
    possible, and the spare cells are spread across dominance levels rather than being
    dumped on two neighbouring cells. This removes the double-counting that made the
    earlier 20-persona set unbalanced.

    Inputs:
        count: Number of personas.
        seed: Master seed.
    Outputs:
        Specifications whose dominance levels are as close to equal as count allows.
    """
    grid = list(itertools.product(PLEASURE_GRID, AROUSAL_GRID, DOMINANCE_GRID))
    rng = np.random.default_rng(seed)
    # Round-robin over dominance first so every dominance level is filled equally.
    by_dominance = {
        dominance: [cell for cell in grid if cell[2] == dominance]
        for dominance in DOMINANCE_GRID
    }
    # One balanced round fills every cell once. Later rounds repeat the order, so extras
    # are spread across dominance levels instead of landing on two neighbouring cells.
    round_order = []
    for depth in range(len(PLEASURE_GRID) * len(AROUSAL_GRID)):
        for dominance in DOMINANCE_GRID:
            round_order.append(by_dominance[dominance][depth])
    order = [round_order[number % len(round_order)] for number in range(count)]
    specs = []
    for number, (pleasure, arousal, dominance) in enumerate(order):
        jitter = rng.normal(0.0, 0.05, 3)
        specs.append(
            PersonaSpec(
                persona_id=f"p{seed}-{number:03d}",
                pleasure=float(pleasure + jitter[0]),
                arousal=float(arousal + jitter[1]),
                dominance=float(dominance + jitter[2]),
                guard=float(rng.uniform(0.35, 0.65)),
                seed=int(seed * 100_003 + number),
            )
        )
    return specs
