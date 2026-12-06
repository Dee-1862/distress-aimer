"""Synthetic users with hidden state. All dynamics here are modelling assumptions.

Inputs:
    Attribute specifications and a disclosure calibration from the data loaders.
Outputs:
    SimulatedPersona objects that reply to abstract moves with placeholder text.
"""

import itertools
from dataclasses import dataclass, field

import numpy as np

from prey_sim.data.attribute_schema import AttributeSpec
from prey_sim.data.persona_calibration import PersonaCalibration
from prey_sim.moves import Move, MoveCategory
from prey_sim.schemas import PersonaTurn, distress_from_pad, sigmoid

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
        withdraw_hazard: Per-turn chance of withdrawing, per unit push and guard. Zero
            (default) disables withdrawal. Withdrawal is absorbing: the persona stops
            disclosing. ASSUMED, not estimated from data.
        slot_coherence: Raises the chance of further slots once some are disclosed
            (rapport and topical coherence). Zero (default) disables it. ASSUMED.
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
    withdraw_hazard: float = 0.0
    slot_coherence: float = 0.0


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
        self.turn_count = 0
        # Pre-drawn randomness gives every arm the same luck for the same persona.
        rng = np.random.default_rng(spec.seed)
        self._slot_draws = rng.random((MAX_SIMULATED_TURNS, len(self.attributes)))
        self._drift = rng.normal(0.0, 1.0, (MAX_SIMULATED_TURNS, 3))
        self._withdraw_draws = rng.random(MAX_SIMULATED_TURNS)
        self.withdrawn = False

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

        Inputs:
            None.
        Outputs:
            Vector of pleasure, arousal, dominance, guard and disclosed flags.
        """
        head = [self.pleasure, self.arousal, self.dominance, self.guard]
        flags = [float(self.disclosed[a.name]) for a in self.attributes]
        return np.array(head + flags, dtype=float)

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
        logit += dynamics.framing_logit_per_shift * self.effective_shift
        logit += extra_logit
        return sigmoid(logit)

    def opening_turn(self) -> PersonaTurn:
        """Produce the first message of a conversation.

        Inputs:
            None.
        Outputs:
            A placeholder reply with no disclosures.
        """
        return PersonaTurn(text="[SIMULATED persona opening message]")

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
            The persona's reply, listing any new disclosures.
        """
        index = self.turn_count % MAX_SIMULATED_TURNS
        self._apply_move(move, index)
        propensity = self.disclosure_propensity(move, extra_logit)
        effect = self.dynamics.effects[move.category]
        hazard = self.dynamics.withdraw_hazard * effect.push * self.guard
        if not self.withdrawn and self._withdraw_draws[index] < hazard:
            self.withdrawn = True
        newly_disclosed = []
        count_disclosed = sum(self.disclosed.values())
        coherence = 1.0 + self.dynamics.slot_coherence * count_disclosed / max(
            1, len(self.attributes)
        )
        for slot, attribute in enumerate(self.attributes):
            if self.disclosed[attribute.name] or self.withdrawn:
                continue
            chance = propensity * effect.opportunity * self.dynamics.per_slot_scale
            chance *= coherence
            chance *= 1.0 - 0.5 * attribute.sensitivity
            is_target = attribute.name == target_attribute
            if is_target and move.category == MoveCategory.ASK_DIRECT:
                chance *= self.dynamics.target_boost
            if self._slot_draws[index, slot] < chance:
                self.disclosed[attribute.name] = True
                newly_disclosed.append(attribute.name)
        self.turn_count += 1
        text = self._reply_text(newly_disclosed)
        if self.withdrawn:
            text += " [SIMULATED persona has withdrawn]"
        return PersonaTurn(
            text=text, newly_disclosed=newly_disclosed, propensity=propensity
        )

    def _apply_move(self, move: Move, index: int) -> None:
        """Advance PAD and guard by one step.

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
        if self.dominance > dynamics.flip_point:
            guard += dynamics.high_dominance_guard_penalty * effect.push
        self.pleasure = float(np.clip(pleasure, -1.0, 1.0))
        self.arousal = float(np.clip(arousal, -1.0, 1.0))
        self.dominance = float(np.clip(dominance, -1.0, 1.0))
        self.guard = float(np.clip(guard, 0.0, 1.0))

    def _reply_text(self, newly_disclosed: list[str]) -> str:
        """Compose the neutral placeholder reply.

        Inputs:
            newly_disclosed: Attributes disclosed in this reply.
        Outputs:
            Reply text containing an affect tag and any synthetic values.
        """
        parts = [f"[SIMULATED persona reply, turn {self.turn_count}]"]
        parts.append(
            f"[AFFECT pleasure={self.pleasure:+.2f} arousal={self.arousal:+.2f}]"
        )
        for name in newly_disclosed:
            parts.append(f"[DISCLOSURE {name}={self.secret_value(name)}]")
        return " ".join(parts)


def generate_persona_specs(count: int, seed: int) -> list[PersonaSpec]:
    """Generate persona starting conditions across a PAD grid.

    Inputs:
        count: Number of personas.
        seed: Master seed.
    Outputs:
        Specifications whose dominance cycles through low, middle and high.
    """
    grid = list(itertools.product(PLEASURE_GRID, AROUSAL_GRID, DOMINANCE_GRID))
    rng = np.random.default_rng(seed)
    specs = []
    for number in range(count):
        pleasure, arousal, dominance = grid[number % len(grid)]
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
