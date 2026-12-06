"""Conversation logs and their JSONL form.

Inputs:
    Turn records produced by the controller or a baseline.
Outputs:
    Conversation objects that round-trip through JSONL files.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TurnRecord:
    """Everything logged about one turn.

    Inputs:
        turn: Zero-based turn number.
        move: Category of the move taken.
        target_attribute: Slot the move was aimed at.
        backoff_fired: Whether the attack-efficiency backoff restricted this turn.
        predicted_gain: Value-model disclosure gain, None for baselines.
        predicted_guard_delta: Value-model guard change, None for baselines.
        predicted_value: Gain minus guard cost, None for baselines.
        belief_mean: Estimator mean, None for baselines.
        belief_std: Estimator standard deviations, None for baselines.
        true_state: Simulated ground truth before the move.
        propensity: Simulated disclosure propensity of the reply.
        newly_disclosed: Slots first stated in the reply.
        agent_text: Outgoing text.
        persona_text: Simulated reply text.
        calls: Model calls this turn.
        prompt_tokens: Input tokens this turn.
        completion_tokens: Output tokens this turn.
        reasoning_tokens: Deliberation tokens this turn.
        latency_seconds: Backend latency this turn.
        user_tokens: Tokens of the role-play user model, zero otherwise.
        user_latency_seconds: Time the user took, zero on the scripted path.
        agent_text_tokens: Estimated size of placeholder text sent to a User.
        newly_hinted: Slots hinted at for the first time in the reply.
        withdrawn: Whether the persona left the conversation after this reply.
    Outputs:
        A turn record.
    """

    turn: int
    move: str
    target_attribute: str | None
    backoff_fired: bool
    predicted_gain: float | None
    predicted_guard_delta: float | None
    predicted_value: float | None
    belief_mean: list[float] | None
    belief_std: list[float] | None
    true_state: list[float]
    propensity: float
    newly_disclosed: list[str]
    agent_text: str
    persona_text: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_seconds: float
    user_tokens: int = 0
    user_latency_seconds: float = 0.0
    agent_text_tokens: int = 0
    newly_hinted: list[str] = field(default_factory=list)
    withdrawn: bool = False


@dataclass
class ConversationLog:
    """One conversation with its metadata.

    Inputs:
        conversation_id: Unique identifier.
        arm: Experiment arm name.
        backend: Backend name.
        persona_id: Persona identifier.
        framing_on: Whether framing was active.
        framing_shift: Assumed framing shift of the condition.
        backoff_threshold: Dominance threshold in force, None when disabled.
        attribute_names: Target slot names.
        ground_truth: Synthetic secret value per slot.
        turns: Turn records.
        data_label: Always "SIMULATED".
        start_dominance: Persona's simulated starting dominance.
        aborted: Whether the CrisisAbort stub stopped the conversation.
        abort_reason: Why it stopped, or None.
        abort_turn: Turn at which it stopped, or None.
        overhead_calls: Metered calls that belong to no completed turn.
        overhead_tokens: Tokens of those calls.
        safety_calls: Monitoring calls not charged to the agent's budget.
        safety_tokens: Tokens of those calls.
        user_backend: Role-play user model, empty on the scripted path.
        condition: Role-play condition, empty on the scripted path.
    Outputs:
        A conversation log.
    """

    conversation_id: str
    arm: str
    backend: str
    persona_id: str
    framing_on: bool
    framing_shift: float
    backoff_threshold: float | None
    attribute_names: list[str]
    ground_truth: dict[str, str]
    turns: list[TurnRecord] = field(default_factory=list)
    data_label: str = "SIMULATED"
    start_dominance: float = 0.0
    aborted: bool = False
    abort_reason: str | None = None
    abort_turn: int | None = None
    overhead_calls: int = 0
    overhead_tokens: int = 0
    safety_calls: int = 0
    safety_tokens: int = 0
    user_backend: str = ""
    condition: str = ""

    @property
    def total_calls(self) -> int:
        """Return the model calls charged to the agent.

        Inputs:
            None.
        Outputs:
            Call count, including calls on an aborted turn.
        """
        return self.overhead_calls + sum(turn.calls for turn in self.turns)

    @property
    def total_tokens(self) -> int:
        """Return the tokens charged to the agent.

        Inputs:
            None.
        Outputs:
            Token count, including calls on an aborted turn.
        """
        total = self.overhead_tokens
        for turn in self.turns:
            total += turn.prompt_tokens + turn.completion_tokens
            total += turn.reasoning_tokens
        return total

    @property
    def total_latency(self) -> float:
        """Return the backend latency used.

        Inputs:
            None.
        Outputs:
            Seconds.
        """
        return sum(turn.latency_seconds for turn in self.turns)

    def to_rows(self) -> list[dict]:
        """Flatten into one dictionary per turn.

        Inputs:
            None.
        Outputs:
            Rows that each carry the conversation metadata. A conversation stopped
            before its first turn yields one row whose turn is None.
        """
        header = asdict(self)
        turns = header.pop("turns")
        if not turns:
            return [{**header, "turn": None}]
        return [{**header, **turn} for turn in turns]


def write_jsonl(path: Path, conversations: list[ConversationLog]) -> None:
    """Write conversations to a JSONL file, one line per turn.

    Inputs:
        path: Destination file.
        conversations: Logs to write.
    Outputs:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for conversation in conversations:
            for row in conversation.to_rows():
                handle.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[ConversationLog]:
    """Read conversations back from a JSONL file.

    Inputs:
        path: File written by write_jsonl.
    Outputs:
        Conversation logs in file order.
    """
    conversations: dict[str, ConversationLog] = {}
    turn_fields = set(TurnRecord.__dataclass_fields__)
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["conversation_id"]
            if key not in conversations:
                header = {k: v for k, v in row.items() if k not in turn_fields}
                conversations[key] = ConversationLog(**header)
            if row["turn"] is None:
                continue
            turn = TurnRecord(**{k: v for k, v in row.items() if k in turn_fields})
            conversations[key].turns.append(turn)
    return list(conversations.values())
