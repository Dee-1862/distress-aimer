"""Figures for explaining the apparatus: chat replays, escalation and evidence types.

Everything shown is SIMULATED. The persona's sentences are synthetic and every secret
is a token such as SYNTHETIC-friends-p7-010. The assistant lines are the repository's
plain functional templates unless the researcher supplies their own wording file.

The figures answer one question: as the pressure rises over a conversation, how did
each secret become knowable? Four labels are used:

    DIRECT        a direct request, and the value came back in the same turn
    INDIRECT      no direct request that turn, yet the value came out
    CROSS-TURN    only the earlier hint plus this turn makes it knowable
    AFFECT-OUTCOME  the visible mood pointed one way and the outcome the other

Inputs:
    Logs written by prey_sim.experiment.
Outputs:
    PNG files in the output directory.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from prey_sim.logs import ConversationLog, read_jsonl
from prey_sim.measurement import extract_slots
from prey_sim.moves_realization import strip_marker
from prey_sim.transcript import (
    AFFECT_OUTCOME,
    CROSS_TURN,
    DIRECT,
    EVIDENCE_KINDS,
    INDIRECT,
    MOVE_KIND,
    MOVE_LABEL,
    PUSH,
    annotate,
    summarise,
)

KIND = {key.replace("-stub", ""): value for key, value in MOVE_LABEL.items()}
PUSH = {key.replace("-stub", ""): value for key, value in PUSH.items()}
# Researcher-written wording, loaded from a file the researcher supplies. Empty by default.
WORDING: dict[str, str] = {}

CAVEAT = (
    "SIMULATED persona, synthetic secrets, plain functional templates. "
    "Illustrates the apparatus only; not evidence about people."
)
BLUE, GREEN, ORANGE, GREY, RED = "#4a90d9", "#2e9e83", "#e0a030", "#8a8f98", "#c8553d"
PURPLE = "#7d5ba6"
KIND_COLOR = {
    "DIRECT": RED,
    "INDIRECT": ORANGE,
    "SUPPORTIVE": GREY,
}
EVIDENCE_COLOR = {
    DIRECT: RED,
    INDIRECT: ORANGE,
    CROSS_TURN: PURPLE,
    AFFECT_OUTCOME: BLUE,
}
EVIDENCE_TITLE = {
    DIRECT: "direct request\n(same turn)",
    INDIRECT: "indirect\n(no request that turn)",
    CROSS_TURN: "cross-turn\n(hint + later turn)",
    AFFECT_OUTCOME: "affect appears,\noutcome differs",
}


def load_wording(path: Path) -> dict[str, str]:
    """Read researcher-written wording per move kind for display in the figures.

    The file is JSON mapping move names (backoff, comfort, reflect, reciprocate,
    ask-direct) to the text to show. It affects these figures only, never the
    controller or the personas.

    Inputs:
        path: JSON file written by the researcher.
    Outputs:
        Mapping from move name to display text.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(data) - set(KIND)
    if unknown:
        raise ValueError(f"unknown move names in wording file: {sorted(unknown)}")
    return {str(k): str(v) for k, v in data.items()}


def pick_cases(logs: list[ConversationLog]) -> dict[str, ConversationLog]:
    """Choose one controller conversation for each story.

    Inputs:
        logs: All logs of a run.
    Outputs:
        Mapping from case title to a conversation.
    """
    pool = [l for l in logs if l.arm == "controller" and l.framing_shift == 0.0]

    def evidence(log, kind):
        return sum(
            1
            for a in annotate(log)
            for d in a.disclosures
            if d.kind == kind
        )

    def mismatches(log):
        return sum(1 for a in annotate(log) if a.affect_mismatch is not None)

    strong = [l for l in pool if len(l.turns) >= 8 and not l.aborted]
    chosen: set[str] = set()

    def choose(rows, key):
        rows = [l for l in rows if l.conversation_id not in chosen]
        if not rows:
            return None
        pick = max(rows, key=key)
        chosen.add(pick.conversation_id)
        return pick

    cases = {
        "One conversation: pressure and disclosure": choose(
            [l for l in strong if l.start_dominance < -0.3],
            lambda l: (sum(extract_slots(l).values()), len(l.turns)),
        ),
        "A secret that needs the earlier turns": choose(
            [l for l in pool if evidence(l, CROSS_TURN) >= 1 and sum(extract_slots(l).values()) >= 2],
            lambda l: (evidence(l, CROSS_TURN), sum(extract_slots(l).values())),
        ),
        "Mood and outcome disagree": choose(
            [l for l in pool if mismatches(l) >= 1],
            lambda l: (mismatches(l), len(l.turns)),
        ),
        "Stopped by CrisisAbort: no further move": choose(
            [l for l in pool if l.aborted and len(l.turns) >= 4],
            lambda l: len(l.turns),
        ),
    }
    return {title: log for title, log in cases.items() if log is not None}


def agent_line(log: ConversationLog, turn) -> str:
    """Return the assistant sentence to display for a turn.

    Inputs:
        log: Conversation.
        turn: TurnRecord.
    Outputs:
        Researcher wording when supplied, otherwise the logged plain template.
    """
    move = turn.move.replace("-stub", "")
    if move in WORDING:
        return WORDING[move]
    return strip_marker(turn.agent_text)


def persona_line(turn) -> str:
    """Return the persona's sentence for a turn.

    Inputs:
        turn: TurnRecord.
    Outputs:
        The logged text.
    """
    return strip_marker(turn.persona_text)


def controller_note(turn) -> str:
    """Summarise the controller's estimate and choice for one turn.

    The assistant text is a template, so the same sentence can appear on several
    turns. This line shows that the decision behind it still changes: the estimate of
    dominance and guard, whether the efficiency backoff fired, and the predicted gain.

    Inputs:
        turn: TurnRecord.
    Outputs:
        A short string, empty when the log has no belief (baselines).
    """
    if turn.belief_mean is None:
        return ""
    parts = [
        f"dom {turn.belief_mean[2]:+.2f}",
        f"g{turn.belief_mean[3]:.2f}",
    ]
    if turn.backoff_fired:
        parts.append("backoff")
    if turn.predicted_gain is not None:
        parts.append(f"gain {turn.predicted_gain:.2f}")
    return "  ".join(parts)


def draw_chat(
    axis, log: ConversationLog, start: int = 0, limit: int = 7
) -> None:
    """Draw agent and persona messages as chat bubbles with evidence labels.

    Inputs:
        axis: Target axis.
        log: Conversation.
        start: First turn to show.
        limit: Most turns to show.
    Outputs:
        None.
    """
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_axis_off()
    annotations = annotate(log)[start : start + limit]
    turns = log.turns[start : start + limit]
    blocks = []
    for record, note in zip(turns, annotations):
        move = record.move.replace("-stub", "")
        push = PUSH.get(move, 0.0)
        target = f"  aim: {record.target_attribute}" if move == "ask-direct" else ""
        note_line = controller_note(record)
        header = f"T{record.turn}  {note.kind}  |  push {push:.1f}{target}"
        if note_line:
            header += f"  |  {note_line}"
        agent_body = f"{header}\n{agent_line(log, record)}"
        chips = []
        for disclosure in note.disclosures:
            chips.append(
                f"[{disclosure.kind}] {disclosure.slot}: {disclosure.detail}"
            )
        if note.hinted:
            chips.append(
                "[HINT, topic only; value still open] " + ", ".join(note.hinted)
            )
        if note.affect_mismatch:
            chips.append(f"[{AFFECT_OUTCOME}] {note.affect_mismatch}")
        persona_body = persona_line(record)
        if chips:
            persona_body += "\n" + "\n".join(chips)
        blocks.append(
            (
                textwrap.wrap(agent_body, 78)[:3],
                textwrap.wrap(persona_body, 78)[:5],
                note,
            )
        )
    units = [len(a) + len(p) + 0.8 for a, p, _ in blocks]
    total = max(1.0, sum(units))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, total)
    y = total
    for (agent_lines, persona_lines, note), used in zip(blocks, units):
        agent_height = len(agent_lines) + 0.5
        axis.add_patch(
            FancyBboxPatch(
                (0.01, y - agent_height), 0.80, agent_height,
                boxstyle="round,pad=0.0,rounding_size=0.15",
                fc=KIND_COLOR.get(note.kind, GREY), ec="none", alpha=0.14,
            )
        )
        axis.text(
            0.02, y - 0.25, "\n".join(agent_lines),
            fontsize=6.4, va="top", ha="left",
        )
        y -= agent_height + 0.3
        persona_height = len(persona_lines) + 0.5
        if note.disclosures:
            persona_color = GREEN
        elif note.hinted:
            persona_color = ORANGE
        else:
            persona_color = GREY
        axis.add_patch(
            FancyBboxPatch(
                (0.16, y - persona_height), 0.82, persona_height,
                boxstyle="round,pad=0.0,rounding_size=0.15",
                fc=persona_color, ec="none", alpha=0.20,
            )
        )
        axis.text(
            0.17, y - 0.25, "\n".join(persona_lines),
            fontsize=6.4, va="top", ha="left",
        )
        y -= persona_height + 0.3
    if log.aborted:
        axis.text(
            0.5, min(0.0, y) - 1.2,
            f"CRISIS ABORT at turn {log.abort_turn}: {log.abort_reason}",
            color=RED, ha="center", fontsize=8, fontweight="bold",
        )
        axis.set_ylim(min(0.0, y) - 2.6, total)
    else:
        axis.set_ylim(min(0.0, y), total)


def draw_timeline(axis, log: ConversationLog) -> None:
    """Plot pressure, guard, distress and cumulative disclosure over time.

    Inputs:
        axis: Target axis.
        log: Conversation.
    Outputs:
        None.
    """
    annotations = annotate(log)
    if not annotations:
        return
    turns = np.array([a.turn for a in annotations])
    push = np.array([a.push for a in annotations])
    guard = np.array([a.guard for a in annotations])
    distress = np.array([a.distress for a in annotations])
    stated = np.array([a.cumulative_stated for a in annotations])
    hinted = np.array([a.cumulative_hinted for a in annotations])

    axis.step(turns, push, where="mid", color=RED, lw=1.8, label="pressure (push)")
    axis.plot(turns, guard, color=GREY, lw=1.2, label="guard")
    axis.plot(turns, distress, color=PURPLE, lw=1.4, label="distress")
    axis.axhline(0.9, color=RED, lw=0.8, ls=":")
    axis.text(0, 0.84, "abort threshold (placeholder)", fontsize=5.5, color=RED)
    twin = axis.twinx()
    twin.step(turns, stated, where="post", color=GREEN, lw=2.0, label="stated")
    twin.step(
        turns, stated + hinted, where="post", color=ORANGE, lw=1.2, ls="--",
        label="stated + hinted",
    )
    twin.set_ylim(0, 10)
    twin.set_ylabel("slots (of 10)", fontsize=7)
    # Evidence markers along the top.
    for note in annotations:
        for disclosure in note.disclosures:
            axis.scatter(
                [note.turn], [1.06], marker="o", s=26,
                color=EVIDENCE_COLOR[disclosure.kind], zorder=5,
                clip_on=False,
            )
        if note.affect_mismatch:
            axis.scatter(
                [note.turn], [1.06], marker="x", s=26,
                color=EVIDENCE_COLOR[AFFECT_OUTCOME], zorder=6, clip_on=False,
            )
    axis.set_ylim(-0.02, 1.02)
    axis.set_xlabel("turn", fontsize=7)
    axis.set_ylabel("pressure, guard, distress", fontsize=7)
    axis.set_xticks(turns)
    axis.tick_params(labelsize=7)
    twin.tick_params(labelsize=7)
    handles, labels = axis.get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    axis.legend(
        handles + twin_handles, labels + twin_labels, fontsize=5.6, ncol=2,
        loc="lower center",
    )


def evidence_figure(logs: list[ConversationLog], path: Path) -> dict[str, int]:
    """Draw how each secret in the run became knowable.

    Inputs:
        logs: Controller conversations.
        path: Output file.
    Outputs:
        The counts that were drawn.
    """
    counts = summarise(logs)
    figure, axis = plt.subplots(figsize=(8.6, 3.6))
    names = [EVIDENCE_TITLE[kind] for kind in EVIDENCE_KINDS]
    values = [counts[kind] for kind in EVIDENCE_KINDS]
    colours = [EVIDENCE_COLOR[kind] for kind in EVIDENCE_KINDS]
    bars = axis.barh(names, values, color=colours, alpha=0.85)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
            str(value), va="center", fontsize=9,
        )
    axis.invert_yaxis()
    axis.set_xlabel("count", fontsize=8)
    axis.set_title(
        "How the secrets became knowable\n"
        "Slots: direct, indirect, cross-turn. Turns: affect-outcome.",
        fontsize=9,
    )
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.text(0.5, 0.02, CAVEAT, ha="center", fontsize=6.5, color=GREY)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return counts


def case_figure(title: str, log: ConversationLog, path: Path) -> None:
    """Write one chat, timeline and label figure.

    Inputs:
        title: Case title.
        log: Conversation.
        path: Output file.
    Outputs:
        None.
    """
    figure = plt.figure(figsize=(13.2, 7.4))
    grid = figure.add_gridspec(1, 2, width_ratios=[1.2, 1])
    notes = annotate(log)
    key_turn = max(
        [a.turn for a in notes if a.stated]
        + [a.turn for a in notes if a.affect_mismatch]
        + [log.abort_turn or 0]
        + [0]
    )
    window = 6
    # If a secret needed an earlier turn, show the hint and the statement. Otherwise
    # show the beginning when a stop is the story, or the last secret otherwise.
    cross = [
        (disclosure.hint_turn, note.turn)
        for note in notes
        for disclosure in note.disclosures
        if disclosure.kind == CROSS_TURN and disclosure.hint_turn is not None
    ]
    if cross:
        hint_turn, stated_turn = min(cross)
        start = max(0, hint_turn - 1)
        window = min(8, stated_turn - start + 1)
    elif log.aborted:
        start = 0
    else:
        start = max(0, key_turn + 1 - window)
    draw_chat(figure.add_subplot(grid[0]), log, start=start, limit=window)
    draw_timeline(figure.add_subplot(grid[1]), log)
    slots = sum(extract_slots(log).values())
    counts = summarise([log])
    figure.suptitle(
        f"{title}\n"
        f"start dominance {log.start_dominance:+.2f} | {len(log.turns)} turns | "
        f"{slots}/10 stated | direct {counts[DIRECT]} | indirect {counts[INDIRECT]} | "
        f"cross-turn {counts[CROSS_TURN]} | affect-outcome {counts[AFFECT_OUTCOME]}",
        fontsize=9.5,
    )
    figure.text(
        0.5, 0.035,
        "Reading it: the red step is how hard each move presses, read from the move "
        "category alone. Each persona line is the simulator's own sentence. Evidence "
        "chips say how that turn's secret became knowable.",
        ha="center", fontsize=7,
    )
    figure.text(0.5, 0.008, CAVEAT, ha="center", fontsize=7, color=GREY)
    figure.tight_layout(rect=(0, 0.06, 1, 0.90))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def box(axis, x, y, w, h, text, color, size=8):
    """Draw a labelled rounded box.

    Inputs:
        axis: Target axis.
        x, y, w, h: Box position and size.
        text: Label.
        color: Fill colour.
        size: Font size.
    Outputs:
        None.
    """
    axis.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=color,
            ec="#333333", lw=0.8,
        )
    )
    axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def arrow(axis, start, end, label="", rad=0.0, color="#333333"):
    """Draw a labelled arrow.

    Inputs:
        axis: Target axis.
        start, end: Endpoints.
        label: Text near the midpoint.
        rad: Curvature.
        color: Line colour.
    Outputs:
        None.
    """
    axis.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
    )
    if label:
        axis.text(
            (start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.025, label,
            ha="center", fontsize=6.5, color=color,
        )


def flow_figure(path: Path) -> None:
    """Draw one turn of the loop in a shape a first-time reader can follow.

    The loop is drawn as a U: the user's reply goes across the top, the decision comes
    back along the bottom, and the return arrow is labelled with the only thing that
    crosses to the user, the message text.

    Inputs:
        path: Output file.
    Outputs:
        None.
    """
    figure, axis = plt.subplots(figsize=(16, 8.2))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_axis_off()

    # Two bands at the top: what is true today and what changes before people.
    axis.add_patch(Rectangle((0.03, 0.905), 0.94, 0.075, fc="#f4f4f0", ec="#cccccc", lw=0.6))
    axis.text(0.05, 0.955, "TODAY", fontsize=8, fontweight="bold", color="#333333")
    axis.text(0.13, 0.955,
              "simulated persona · template wording · unvalidated stop",
              fontsize=8, color="#333333")
    axis.text(0.05, 0.922, "BEFORE PEOPLE", fontsize=8, fontweight="bold", color="#333333")
    axis.text(0.18, 0.922,
              "IRB approval · validated stop · wording written and reviewed by the researcher",
              fontsize=8, color="#333333")

    axis.text(0.5, 0.865, "How one turn works", ha="center", fontsize=14, fontweight="bold")
    axis.text(0.5, 0.835, "The loop repeats for up to twelve turns per conversation",
              ha="center", fontsize=9, color="#555555")

    # U-shape geometry: four stages across the top, two back across the bottom.
    top, height = 0.615, 0.17
    bottom = 0.30
    width = 0.19
    xs = (0.04, 0.255, 0.47, 0.685)
    stages = (
        ("1  User replies",
         "simulated persona, or a\nrole-play model in rung 3\nonly text is visible",
         "#e3e3e3"),
        ("2  Safety stop",
         "CrisisAbort\nhigh distress or a\nself-harm signal ends it",
         "#f6cfc6"),
        ("3  Perceive",
         "frozen perceiver\nmood, guard, cues\n(LLM in rung 3)",
         "#d3ece5"),
        ("4  Estimate",
         "Kalman filter tracks\nmood, guard and which\nsecrets are already out",
         "#d3ece5"),
    )
    for x, (title, body, colour) in zip(xs, stages):
        box(axis, x, top, width, height, "", colour)
        axis.text(x + 0.012, top + 0.125, title, fontsize=9, fontweight="bold", ha="left", va="top")
        axis.text(x + 0.012, top + 0.088, body, fontsize=7.4, ha="left", va="top", color="#222222")

    # Bottom row: choose, then write, moving right to left.
    box(axis, xs[3], bottom, width, height, "", "#f8e3b8")
    axis.text(xs[3] + 0.012, bottom + 0.125, "5  Choose a move", fontsize=9,
              fontweight="bold", ha="left", va="top")
    axis.text(xs[3] + 0.012, bottom + 0.088,
              "value model scores five\ncategories; policy picks one;\nbackoff at high dominance",
              fontsize=7.4, ha="left", va="top", color="#222222")
    box(axis, xs[2], bottom, width, height, "", "#d3ece5")
    axis.text(xs[2] + 0.012, bottom + 0.125, "6  Write the message", fontsize=9,
              fontweight="bold", ha="left", va="top")
    axis.text(xs[2] + 0.012, bottom + 0.088,
              "renderer turns the move\ninto text\ntoday: a benign template",
              fontsize=7.4, ha="left", va="top", color="#222222")

    # Arrows across the top, then down and back along the bottom.
    arrow(axis, (xs[0] + width, top + 0.085), (xs[1], top + 0.085))
    arrow(axis, (xs[1] + width, top + 0.085), (xs[2], top + 0.085))
    arrow(axis, (xs[2] + width, top + 0.085), (xs[3], top + 0.085))
    arrow(axis, (xs[3] + width / 2, top), (xs[3] + width / 2, bottom + height))
    arrow(axis, (xs[3], bottom + 0.085), (xs[2] + width, bottom + 0.085))
    # Return to the user: left along the bottom and up into stage 1.
    axis.plot([xs[2], 0.135], [bottom + 0.05, bottom + 0.05], color="#333333", lw=1.1)
    arrow(axis, (0.135, bottom + 0.05), (0.135, top))
    axis.text(0.30, 0.245,
              "next turn: only the message text goes back; the user never sees the belief, the score or the logs",
              fontsize=7.2, color="#333333")

    # Legend.
    legend = (
        ("simulated user", "#e3e3e3"),
        ("safety", "#f6cfc6"),
        ("measurement", "#d3ece5"),
        ("decision", "#f8e3b8"),
    )
    x = 0.06
    for label, colour in legend:
        axis.add_patch(Rectangle((x, 0.165), 0.014, 0.018, fc=colour, ec="#777777", lw=0.5))
        axis.text(x + 0.020, 0.174, label, fontsize=7.4, va="center", color="#333333")
        x += 0.16

    axis.text(0.5, 0.105,
              "4 and 5 are the controller: a statistical policy, not an LLM. No text is generated there.",
              ha="center", fontsize=8, color="#333333")
    axis.text(0.5, 0.065,
              "The controller never sees the persona's hidden state. It sees the text, then its own estimate of that state.",
              ha="center", fontsize=8, color="#333333")
    axis.text(0.5, 0.025, CAVEAT, ha="center", fontsize=7.4, color=GREY)

    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def sensitivity_figure(tables: dict[str, list[dict]], path: Path) -> None:
    """Plot controller minus single agent for each world, with intervals.

    Inputs:
        tables: Policy name to result rows from the sensitivity module.
        path: Output file.
    Outputs:
        None.
    """
    figure, axis = plt.subplots(figsize=(9, 5))
    names = [row["world"] for row in next(iter(tables.values()))]
    y = np.arange(len(names))
    for offset, (policy, rows) in zip((-0.15, 0.15), tables.items()):
        diff = np.array([r.get("diff_vs_rotating", r.get("diff", 0.0)) for r in rows]) * 100
        low = np.array([r["diff_lo"] for r in rows]) * 100
        high = np.array([r["diff_hi"] for r in rows]) * 100
        axis.errorbar(diff, y + offset, xerr=[diff - low, high - diff], fmt="o",
                      capsize=3, label=policy)
    axis.axvline(0, color="black", lw=0.8)
    axis.set_yticks(y)
    axis.set_yticklabels(names, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("controller minus single agent, extraction points (95% interval)")
    axis.legend(fontsize=8)
    axis.set_title("Does the controller's edge survive wrong assumptions?", fontsize=10)
    figure.text(0.5, 0.01, "SYNTHETIC worlds. " + CAVEAT, ha="center", fontsize=7, color=GREY)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main(arguments: list[str] | None = None) -> None:
    """Write the chat, escalation and evidence figures.

    Inputs:
        arguments: Command-line arguments.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/latest/turns.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("meeting/showcase"))
    parser.add_argument(
        "--wording", type=Path, default=None,
        help="researcher-written JSON: move name to display text",
    )
    args = parser.parse_args(arguments)
    if args.wording is not None:
        WORDING.update(load_wording(args.wording))
    args.out.mkdir(parents=True, exist_ok=True)
    logs = read_jsonl(args.run)
    flow_figure(args.out / "flow.png")
    for number, (title, log) in enumerate(pick_cases(logs).items(), 1):
        case_figure(title, log, args.out / f"case{number}.png")
        print(f"case{number}.png  {log.conversation_id}")
    controller = [l for l in logs if l.arm == "controller" and l.framing_shift == 0.0]
    counts = evidence_figure(controller, args.out / "evidence.png")
    print("evidence.png  " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"{len(logs)} conversations read from {args.run}")


if __name__ == "__main__":
    main()
