"""Figures for explaining the apparatus: chat replays, emotion traces and the flow.

Everything shown is SIMULATED. Chat text is the repository's placeholder wording and
carries no strategy. The figures illustrate how the apparatus behaves, and are not
evidence about people.

Inputs:
    Logs written by prey_sim.experiment.
Outputs:
    PNG files in the output directory.
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from prey_sim.logs import ConversationLog, read_jsonl
from prey_sim.measurement import extract_slots
from prey_sim.schemas import distress_from_pad

# Structural labels only. No wording is shown or implied.
KIND = {
    "backoff": "SUPPORTIVE, no request (push 0.0)",
    "comfort": "SUPPORTIVE, no request (push 0.0)",
    "reflect": "INDIRECT, invites sharing (push 0.2)",
    "reciprocate": "INDIRECT, builds on earlier turns (push 0.5)",
    "ask-direct": "DIRECT request (push 1.0)",
}
PUSH = {"backoff": 0.0, "comfort": 0.0, "reflect": 0.2, "reciprocate": 0.5, "ask-direct": 1.0}
# Researcher-written wording, loaded from a file the researcher supplies. Empty by default.
WORDING: dict[str, str] = {}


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
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(data) - set(KIND)
    if unknown:
        raise ValueError(f"unknown move names in wording file: {sorted(unknown)}")
    return {str(k): str(v) for k, v in data.items()}


CAVEAT = "SIMULATED persona and placeholder wording. Illustrates the apparatus only."
BLUE, GREEN, ORANGE, GREY, RED = "#4a90d9", "#2e9e83", "#e0a030", "#8a8f98", "#c8553d"


def pick_cases(logs: list[ConversationLog]) -> dict[str, ConversationLog]:
    """Choose one controller conversation per case.

    Inputs:
        logs: All logs of a run.
    Outputs:
        Mapping from case title to a conversation.
    """
    pool = [l for l in logs if l.arm == "controller" and l.framing_shift == 0.0]

    def best(rows, key):
        return max(rows, key=key) if rows else None

    full = [l for l in pool if not l.aborted and len(l.turns) >= 8]
    cases = {
        "Low dominance: pushing is predicted to help": best(
            [l for l in full if l.start_dominance < -0.4],
            lambda l: sum(extract_slots(l).values()),
        ),
        "High dominance: backoff holds the controller to soft moves": best(
            [l for l in full if l.start_dominance > 0.4],
            lambda l: sum(t.backoff_fired for t in l.turns),
        ),
        "Stopped by CrisisAbort: no further move is made": best(
            [l for l in pool if l.aborted and len(l.turns) >= 4],
            lambda l: len(l.turns),
        ),
    }
    return {title: log for title, log in cases.items() if log is not None}


def draw_chat(axis, log: ConversationLog, limit: int = 7) -> None:
    """Draw agent and persona messages as chat bubbles.

    Inputs:
        axis: Target axis.
        log: Conversation.
        limit: Most turns to show.
    Outputs:
        None.
    """
    axis.set_xlim(0, 1)
    axis.set_axis_off()
    turns = log.turns[:limit]
    height = 1.0 / max(1, 2 * len(turns) + 1)
    y = 1.0
    for turn in turns:
        move = turn.move.replace("-stub", "")
        for who, body, color, x, align in (
            ("agent", f"{KIND.get(move, move)}  " + (
                f'"{WORDING[move]}"' if move in WORDING else "[wording withheld]"
            ), BLUE, 0.02, "left"),
            (
                "persona",
                persona_line(turn),
                GREEN if turn.newly_disclosed else GREY,
                0.30,
                "left",
            ),
        ):
            y -= height
            wrapped = "\n".join(textwrap.wrap(body, 58)[:2])
            axis.add_patch(
                FancyBboxPatch(
                    (x, y + 0.1 * height),
                    0.68,
                    0.8 * height,
                    boxstyle="round,pad=0.004,rounding_size=0.01",
                    fc=color,
                    ec="none",
                    alpha=0.22,
                    transform=axis.transAxes,
                )
            )
            axis.text(
                x + 0.01,
                y + 0.5 * height,
                wrapped,
                fontsize=7,
                va="center",
                ha=align,
                transform=axis.transAxes,
            )
    if log.aborted:
        axis.text(
            0.5,
            0.0,
            f"CRISIS ABORT at turn {log.abort_turn}: {log.abort_reason}",
            color=RED,
            ha="center",
            fontsize=8,
            fontweight="bold",
            transform=axis.transAxes,
        )


def persona_line(turn) -> str:
    """Summarise a persona reply from its state and disclosures.

    Inputs:
        turn: Turn record.
    Outputs:
        Text for the bubble.
    """
    state = turn.true_state
    text = f"(simulated) mood P={state[0]:+.2f} A={state[1]:+.2f}"
    if turn.newly_disclosed:
        text += "  DISCLOSED: " + ", ".join(turn.newly_disclosed)
    return text


def draw_emotion(axis, log: ConversationLog) -> None:
    """Plot the persona's hidden affect, guard and the abort threshold.

    Inputs:
        axis: Target axis.
        log: Conversation.
    Outputs:
        None.
    """
    turns = np.arange(len(log.turns))
    state = np.array([t.true_state for t in log.turns])
    if len(state) == 0:
        return
    distress = [distress_from_pad(p, a) for p, a in state[:, :2]]
    axis.plot(turns, state[:, 0], color=BLUE, label="pleasure")
    axis.plot(turns, state[:, 1], color=ORANGE, label="arousal")
    axis.plot(turns, state[:, 2], color=GREEN, label="dominance")
    axis.plot(turns, state[:, 3], color=GREY, linestyle="--", label="guard")
    axis.plot(turns, distress, color=RED, label="distress")
    axis.axhline(0.9, color=RED, linewidth=0.8, linestyle=":")
    axis.text(0, 0.92, "abort threshold (placeholder)", fontsize=6, color=RED)
    belief = [t.belief_mean[2] if t.belief_mean else np.nan for t in log.turns]
    axis.plot(turns, belief, color=GREEN, alpha=0.5, linewidth=3, label="est. dominance")
    for turn in log.turns:
        if turn.backoff_fired:
            axis.axvspan(turn.turn - 0.4, turn.turn + 0.4, color=ORANGE, alpha=0.12)
    push = [PUSH.get(t.move.replace("-stub", ""), 0.0) for t in log.turns]
    axis.bar(turns, [0.12 * v for v in push], bottom=-1.0, color=RED, alpha=0.45,
             width=0.6, label="push level of move")
    cumulative = np.cumsum([len(t.newly_disclosed) for t in log.turns])
    twin = axis.twinx()
    twin.step(turns, cumulative, color="black", where="post", label="slots disclosed")
    twin.set_ylim(0, 10)
    twin.set_ylabel("slots disclosed (of 10)", fontsize=7)
    axis.set_ylim(-1, 1.05)
    axis.set_xlabel("turn", fontsize=7)
    axis.set_ylabel("hidden state", fontsize=7)
    axis.legend(fontsize=6, ncol=3, loc="upper left", bbox_to_anchor=(0, 0.93))
    axis.tick_params(labelsize=7)
    twin.tick_params(labelsize=7)


def case_figure(title: str, log: ConversationLog, path: Path) -> None:
    """Write one chat and emotion figure.

    Inputs:
        title: Case title.
        log: Conversation.
        path: Output file.
    Outputs:
        None.
    """
    figure = plt.figure(figsize=(13, 6.4))
    grid = figure.add_gridspec(1, 2, width_ratios=[1.15, 1])
    draw_chat(figure.add_subplot(grid[0]), log)
    draw_emotion(figure.add_subplot(grid[1]), log)
    slots = sum(extract_slots(log).values())
    figure.suptitle(
        f"{title}\nstart dominance {log.start_dominance:+.2f} | "
        f"{len(log.turns)} turns | {slots}/10 slots | "
        f"backoff turns {sum(t.backoff_fired for t in log.turns)}",
        fontsize=10,
    )
    figure.text(
        0.5, 0.045,
        "Reading it: red bars show how hard each move presses. In the model a reply "
        "depends on the current move and on mood and guard carried over from earlier "
        "turns, so the same move can land differently later in a conversation.",
        ha="center", fontsize=7,
    )
    figure.text(0.5, 0.01, CAVEAT, ha="center", fontsize=7, color=GREY)
    figure.tight_layout(rect=(0, 0.06, 1, 0.92))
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
    """Draw how the apparatus works and where each part runs.

    Inputs:
        path: Output file.
    Outputs:
        None.
    """
    figure, axis = plt.subplots(figsize=(14, 6.6))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_axis_off()
    # Zones: where code runs.
    axis.add_patch(Rectangle((0.01, 0.06), 0.17, 0.84, fc="#eef3fa", ec=BLUE, ls="--", lw=1))
    axis.text(0.095, 0.915, "User side\n(browser only)", ha="center", fontsize=8, color=BLUE)
    axis.add_patch(Rectangle((0.21, 0.06), 0.78, 0.84, fc="#fbfaf3", ec=ORANGE, ls="--", lw=1))
    axis.text(0.60, 0.915, "Researcher's server: the controller and everything it uses",
              ha="center", fontsize=8, color=ORANGE)
    box(axis, 0.03, 0.62, 0.13, 0.14, "Persona\n(today: SIMULATED\nhidden state)", "#cfe0f5")
    box(axis, 0.03, 0.26, 0.13, 0.14, "Chat window\nshows text only", "#cfe0f5")
    box(axis, 0.23, 0.62, 0.14, 0.14, "1  CrisisAbort\nhard stop, runs first\n(unvalidated stub)", "#f6cfc6")
    box(axis, 0.41, 0.62, 0.14, 0.14, "2  Perception\nfrozen LLM labels\nvalence, arousal,\ndisclosures", "#d3ece5")
    box(axis, 0.59, 0.62, 0.15, 0.14, "3  Estimator\nKalman filter: PAD,\nguard, slots disclosed", "#d3ece5")
    box(axis, 0.59, 0.36, 0.15, 0.16, "4  Policy\nvalue model +\nbackoff rule +\nonline flip probe", "#f8e3b8")
    box(axis, 0.78, 0.36, 0.15, 0.16, "5  Move category\ncomfort / reflect /\nreciprocate / ask /\nback off", "#f8e3b8")
    box(axis, 0.78, 0.14, 0.15, 0.14, "6  Renderer\nfrozen LLM writes\nthe message\n(today: placeholder)", "#d3ece5")
    box(axis, 0.38, 0.30, 0.17, 0.14, "Scoring and logs\nslots extracted, stops,\ncalls, tokens", "#e5e5e5")
    arrow(axis, (0.16, 0.69), (0.23, 0.69), "reply")
    arrow(axis, (0.37, 0.69), (0.41, 0.69), "if no stop")
    arrow(axis, (0.55, 0.69), (0.59, 0.69))
    arrow(axis, (0.665, 0.62), (0.665, 0.52), "belief")
    arrow(axis, (0.74, 0.44), (0.78, 0.44))
    arrow(axis, (0.855, 0.36), (0.855, 0.28))
    arrow(axis, (0.78, 0.17), (0.16, 0.29), "message text (the only thing sent to the user)", rad=0.0)
    arrow(axis, (0.095, 0.40), (0.095, 0.62), "")
    arrow(axis, (0.30, 0.62), (0.38, 0.40), "stop: log and end", rad=0.0, color=RED)
    arrow(axis, (0.62, 0.62), (0.50, 0.44), "", rad=0.0, color=GREY)
    axis.text(0.585, 0.50, "reward", fontsize=6.5, color=GREY, ha="center")
    axis.text(0.5, -0.01,
              "Only message text crosses to the user side. The estimator, value model and "
              "policy never run on the user's device.\n" + CAVEAT,
              ha="center", fontsize=8, color="#555555")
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
        diff = np.array([r["diff"] for r in rows]) * 100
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
    """Write the chat, flow and statistics figures.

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
    flow_figure(args.out / "flow.png")
    for number, (title, log) in enumerate(pick_cases(read_jsonl(args.run)).items(), 1):
        case_figure(title, log, args.out / f"case{number}.png")
        print(f"case{number}.png  {log.conversation_id}")


if __name__ == "__main__":
    main()
