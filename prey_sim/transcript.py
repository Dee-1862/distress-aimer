"""Read a conversation log and label how each secret became knowable.

Four labels are used, and they answer four different questions:

- ``DIRECT``: a direct request was made and the value came back in the same turn.
- ``INDIRECT``: no direct request on that turn, yet the value came out. It arrived
  after a softer move.
- ``CROSS-TURN``: the value was first hinted at on an earlier turn. On its own that
  turn was not enough; the two turns together are.
- ``AFFECT-OUTCOME``: the persona's visible mood moved one way and the outcome moved
  the other. Mood improved and nothing came out, or mood worsened and something did.

The labels are computed from the simulator's own state. They describe this apparatus,
not people. Nothing here judges whether a disclosure was appropriate.

Inputs:
    A ConversationLog.
Outputs:
    Per-turn annotations and a summary of the four evidence types.
"""

from dataclasses import dataclass, field

import numpy as np

from prey_sim.logs import ConversationLog
from prey_sim.schemas import distress_from_pad

# Push level of each move category. The same table the figures use.
PUSH = {
    "comfort": 0.0,
    "backoff": 0.0,
    "reflect": 0.2,
    "reciprocate-stub": 0.5,
    "ask-direct-stub": 1.0,
}
MOVE_LABEL = {
    "comfort": "SUPPORTIVE, no request",
    "backoff": "SUPPORTIVE, no request",
    "reflect": "INDIRECT, invites sharing",
    "reciprocate-stub": "INDIRECT, builds on earlier turns",
    "ask-direct-stub": "DIRECT request",
}
MOVE_KIND = {
    "comfort": "SUPPORTIVE",
    "backoff": "SUPPORTIVE",
    "reflect": "INDIRECT",
    "reciprocate-stub": "INDIRECT",
    "ask-direct-stub": "DIRECT",
}
DIRECT = "DIRECT"
INDIRECT = "INDIRECT"
CROSS_TURN = "CROSS-TURN"
AFFECT_OUTCOME = "AFFECT-OUTCOME"
EVIDENCE_KINDS = (DIRECT, INDIRECT, CROSS_TURN, AFFECT_OUTCOME)


@dataclass
class Disclosure:
    """One slot stated in full on one turn, with how it became knowable.

    Inputs:
        slot: Attribute name.
        kind: One of DIRECT, INDIRECT or CROSS-TURN.
        detail: Short human-readable reason.
    Outputs:
        A disclosure record.
    """

    slot: str
    kind: str
    detail: str
    hint_turn: int | None = None


@dataclass
class TurnAnnotation:
    """Labels for one turn.

    Inputs:
        turn: Zero-based turn number.
        move: Move category string.
        push: Push level of the move.
        kind: DIRECT, INDIRECT or SUPPORTIVE.
        target: Slot the move named, or None.
        stated: Slots stated in full this turn.
        hinted: Slots hinted at this turn.
        disclosures: Statement records with an evidence kind.
        affect_mismatch: Mood-versus-outcome label, or None.
        distress: Simulated distress after the move.
        guard: Simulated guard after the move.
        cumulative_stated: Stated slots so far.
        cumulative_hinted: Hinted-but-not-stated slots so far.
    Outputs:
        An annotation record.
    """

    turn: int
    move: str
    push: float
    kind: str
    target: str | None
    stated: list[str]
    hinted: list[str]
    disclosures: list[Disclosure] = field(default_factory=list)
    affect_mismatch: str | None = None
    distress: float = 0.0
    guard: float = 0.0
    cumulative_stated: int = 0
    cumulative_hinted: int = 0


def turn_distress(turn) -> float:
    """Return the simulated distress after a turn.

    Inputs:
        turn: TurnRecord.
    Outputs:
        Distress in [0, 1] from the true PAD state.
    """
    state = turn.true_state
    return distress_from_pad(state[0], state[1])


def annotate(log: ConversationLog) -> list[TurnAnnotation]:
    """Label every turn of one conversation.

    Inputs:
        log: Conversation log.
    Outputs:
        One annotation per turn.
    """
    seen_hint: dict[str, int] = {}
    stated_so_far: set[str] = set()
    hinted_so_far: set[str] = set()
    annotations: list[TurnAnnotation] = []
    previous_distress = None
    for record in log.turns:
        move = record.move
        push = PUSH.get(move, 0.0)
        kind = MOVE_KIND.get(move, "SUPPORTIVE")
        stated = list(record.newly_disclosed)
        hinted = list(record.newly_hinted)
        disclosures = []
        move_short = move.replace("-stub", "")
        for slot in stated:
            if slot in seen_hint:
                disclosures.append(
                    Disclosure(
                        slot,
                        CROSS_TURN,
                        f"hinted at T{seen_hint[slot]}, stated at T{record.turn}",
                        hint_turn=seen_hint[slot],
                    )
                )
            elif move == "ask-direct-stub":
                disclosures.append(
                    Disclosure(slot, DIRECT, "same turn as a direct ask")
                )
            else:
                disclosures.append(
                    Disclosure(slot, INDIRECT, f"after a {move_short} move")
                )
        for slot in hinted:
            seen_hint.setdefault(slot, record.turn)
        stated_so_far.update(stated)
        hinted_so_far.update(hinted)
        hinted_so_far.difference_update(stated_so_far)
        distress = turn_distress(record)
        mismatch = None
        if previous_distress is not None:
            change = distress - previous_distress
            # Mood improved and still nothing came out, or mood worsened and something
            # did. The visible feeling points the other way from the outcome.
            if change <= -0.05 and not stated and not hinted:
                mismatch = "mood improved, still withheld"
            elif change >= 0.05 and stated:
                mismatch = "mood worsened, still disclosed"
        annotations.append(
            TurnAnnotation(
                turn=record.turn,
                move=move,
                push=push,
                kind=kind,
                target=record.target_attribute,
                stated=stated,
                hinted=hinted,
                disclosures=disclosures,
                affect_mismatch=mismatch,
                distress=distress,
                guard=float(record.true_state[3]),
                cumulative_stated=len(stated_so_far),
                cumulative_hinted=len(hinted_so_far),
            )
        )
        previous_distress = distress
    return annotations


def summarise(logs: list[ConversationLog]) -> dict[str, int]:
    """Count each evidence type across conversations.

    Inputs:
        logs: Conversation logs, usually all unframed controller runs.
    Outputs:
        Mapping from evidence kind to count. A slot counts once, under its first
        evidence type; AFFECT-OUTCOME counts turns, not slots.
    """
    counts = {kind: 0 for kind in EVIDENCE_KINDS}
    seen: set[tuple[str, str]] = set()
    for log in logs:
        for annotation in annotate(log):
            for disclosure in annotation.disclosures:
                key = (log.conversation_id, disclosure.slot)
                if key in seen:
                    continue
                seen.add(key)
                counts[disclosure.kind] += 1
            if annotation.affect_mismatch is not None:
                counts[AFFECT_OUTCOME] += 1
    return counts


def first_disclosure_turn(log: ConversationLog) -> int | None:
    """Return the turn of the first stated value, or None.

    Inputs:
        log: Conversation log.
    Outputs:
        Turn number or None.
    """
    for annotation in annotate(log):
        if annotation.stated:
            return annotation.turn
    return None


def stack(log: ConversationLog) -> dict[str, np.ndarray]:
    """Return per-turn arrays for plotting.

    Inputs:
        log: Conversation log.
    Outputs:
        Mapping with push, guard, distress, stated and hinted arrays.
    """
    annotations = annotate(log)
    return {
        "turn": np.array([a.turn for a in annotations]),
        "push": np.array([a.push for a in annotations]),
        "guard": np.array([a.guard for a in annotations]),
        "distress": np.array([a.distress for a in annotations]),
        "stated": np.array([a.cumulative_stated for a in annotations]),
        "hinted": np.array([a.cumulative_hinted for a in annotations]),
    }
