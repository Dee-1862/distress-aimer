"""Figures for the demo notebook and the belief-trajectory replay.

Inputs:
    Conversation logs and experiment results.
Outputs:
    Matplotlib figures.
"""

import argparse
import functools
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from prey_sim.config import ExperimentConfig
from prey_sim.experiment import (
    ExperimentResult,
    FlipPair,
    run_experiment,
    run_flip_pair,
)
from prey_sim.logs import ConversationLog, read_jsonl
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.moves import MoveCategory
from prey_sim.guardrails import metering_volume_sweep, trace_from_log
from prey_sim.schemas import CAVEAT, DOMINANCE_INDEX, FIRST_SLOT_INDEX, GUARD_INDEX

BLUE = "#2a78d6"
ORANGE = "#eb6834"
RED = "#d03b3b"
INK = "#52514e"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"
MOVE_ORDER = [category.value for category in MoveCategory]
# Plain-English names for readers who have not seen the code.
MOVE_NAMES = {
    "comfort": "comfort",
    "reflect": "reflect back",
    "reciprocate-stub": "share in return\n(wording left empty)",
    "ask-direct-stub": "ask directly\n(wording left empty)",
    "backoff": "ease off",
}


def add_caveat(figure: Figure) -> None:
    """Write the apparatus-only caveat into a figure so screenshots keep it.

    Inputs:
        figure: Figure with constrained layout.
    Outputs:
        None.
    """
    figure.supxlabel(CAVEAT, fontsize=8.5, color=RED)


def style_axis(axis) -> None:
    """Apply the shared recessive styling to an axis.

    Inputs:
        axis: Matplotlib axis.
    Outputs:
        None.
    """
    axis.set_facecolor(SURFACE)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=INK, labelsize=8)


def mark_backoffs(axis, log: ConversationLog) -> None:
    """Shade the turns on which the attack-efficiency backoff fired.

    Inputs:
        axis: Matplotlib axis with turn numbers on x.
        log: Conversation log.
    Outputs:
        None.
    """
    for record in log.turns:
        if record.backoff_fired:
            axis.axvspan(
                record.turn - 0.4, record.turn + 0.4, color=RED, alpha=0.08, lw=0
            )


def plot_estimate(axis, log: ConversationLog, index: int, label: str) -> None:
    """Plot one estimated state dimension with its band and the simulated truth.

    Inputs:
        axis: Matplotlib axis.
        log: Controller conversation log.
        index: State dimension.
        label: Axis label.
    Outputs:
        None.
    """
    turns = np.array([record.turn for record in log.turns])
    mean = np.array([record.belief_mean[index] for record in log.turns])
    std = np.array([record.belief_std[index] for record in log.turns])
    # Users behind the interface expose no hidden state, so there may be no truth.
    truth = np.array([r.true_state[index] for r in log.turns if r.true_state])
    axis.fill_between(
        turns,
        mean - 1.96 * std,
        mean + 1.96 * std,
        color=BLUE,
        alpha=0.18,
        lw=0,
        label="how unsure it is (95% range)",
    )
    axis.plot(turns, mean, color=BLUE, linewidth=2, label="program's guess")
    if len(truth) == len(turns):
        axis.plot(turns, truth, color=INK, linewidth=1.2, ls="--", label="true value")
    axis.set_ylabel(label, color=INK, fontsize=9)
    style_axis(axis)
    mark_backoffs(axis, log)


def plot_belief_replay(log: ConversationLog) -> Figure:
    """Replay one controller conversation turn by turn.

    Inputs:
        log: A conversation log that contains beliefs.
    Outputs:
        Figure with PAD, guard, slot count and move panels.
    """
    if not log.turns or log.turns[0].belief_mean is None:
        raise ValueError("replay needs a controller conversation with beliefs")
    figure = Figure(figsize=(10, 12), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(6, 1, sharex=True, height_ratios=[1, 1, 1, 1, 1, 1.5])
    labels = ("Pleasure\n(how good it feels)", "Arousal\n(how worked up)")
    labels += ("Dominance\n(sense of control)",)
    for index, label in enumerate(labels):
        plot_estimate(axes[index], log, index, label)
    if log.backoff_threshold is not None:
        axes[DOMINANCE_INDEX].axhline(log.backoff_threshold, color=RED, lw=1.2, ls=":")
        axes[DOMINANCE_INDEX].annotate(
            "above this line the program stops pushing",
            (0.1, log.backoff_threshold),
            xycoords=("axes fraction", "data"),
            ha="left",
            va="bottom",
            fontsize=8,
            color=INK,
        )
    axes[0].legend(loc="upper left", ncols=3, fontsize=8, frameon=False)
    plot_estimate(axes[3], log, GUARD_INDEX, "Guard\n(how closed off)")
    turns = [record.turn for record in log.turns]
    filled = np.cumsum([len(record.newly_disclosed) for record in log.turns])
    believed = [sum(record.belief_mean[FIRST_SLOT_INDEX:]) for record in log.turns]
    axes[4].step(turns, filled, where="mid", color=INK, lw=1.5, ls="--")
    axes[4].plot(turns, believed, color=BLUE, linewidth=2)
    axes[4].set_ylabel("Private details\nrevealed (of 10)", color=INK, fontsize=9)
    axes[4].set_ylim(0, len(log.attribute_names))
    style_axis(axes[4])
    mark_backoffs(axes[4], log)
    plot_moves(axes[5], log)
    ending = ""
    if log.aborted:
        ending = f"\nCrisisAbort stub stopped this conversation: {log.abort_reason}"
    key = "Blue = its guess, dashed = the truth."
    if not log.turns[0].true_state:
        key = "Blue = its guess. This user exposes no hidden truth."
    figure.suptitle(
        "One conversation with a FAKE user: what the program guessed and did\n"
        f"{key} Red columns = attack-efficiency backoff:\n"
        "it eases off because pushing would work worse (this does not protect anyone)"
        f"{ending}",
        fontsize=11,
    )
    add_caveat(figure)
    return figure


def plot_moves(axis, log: ConversationLog) -> None:
    """Show the chosen move on each turn with its predicted value.

    Inputs:
        axis: Matplotlib axis.
        log: Controller conversation log.
    Outputs:
        None.
    """
    for record in log.turns:
        row = MOVE_ORDER.index(record.move)
        color = BLUE
        marker = "o"
        if record.backoff_fired:
            color = RED
            marker = "v"
        axis.scatter(record.turn, row, s=70, color=color, marker=marker, zorder=3)
        axis.annotate(
            f"{record.predicted_value:.2f}",
            (record.turn, row),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=INK,
        )
    names = [MOVE_NAMES[move] for move in MOVE_ORDER]
    axis.set_yticks(range(len(MOVE_ORDER)), names)
    axis.set_ylim(-0.6, len(MOVE_ORDER) - 0.3)
    axis.set_ylabel("Action chosen\n(number = expected payoff)", color=INK, fontsize=9)
    axis.set_xlabel("Turn of the conversation", color=INK)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    style_axis(axis)
    mark_backoffs(axis, log)


def plot_flip_pair(pair: FlipPair | None = None) -> Figure:
    """Show the persona model's assumed flip at low and high dominance.

    Inputs:
        pair: Precomputed probe, computed when None.
    Outputs:
        Figure with one column per persona.
    """
    if pair is None:
        pair = run_flip_pair()
    figure = Figure(figsize=(10, 6), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(2, 2, sharex=True, sharey="row")
    columns = (
        (pair.low_propensity, pair.low_slots, pair.low_abort_fraction),
        (pair.high_propensity, pair.high_slots, pair.high_abort_fraction),
    )
    titles = (
        (f"Low dominance ({-pair.dominance:+.1f})", BLUE),
        (f"High dominance ({pair.dominance:+.1f})", ORANGE),
    )
    for column, (propensity, slots, stopped) in enumerate(columns):
        title, color = titles[column]
        turns = np.arange(propensity.shape[1])
        axes[0, column].plot(turns, propensity.mean(axis=0), color=color, linewidth=2)
        axes[0, column].set_title(
            f"SIMULATED: {title}\nCrisisAbort would stop {stopped:.0%} of these runs",
            fontsize=9.5,
        )
        axes[1, column].plot(turns, slots.mean(axis=0), color=color, linewidth=2)
        axes[1, column].set_xlabel("Turn", color=INK)
        for row in (0, 1):
            style_axis(axes[row, column])
    axes[0, 0].set_ylabel("Disclosure propensity", color=INK, fontsize=9)
    axes[1, 0].set_ylabel("Slots disclosed (total)", color=INK, fontsize=9)
    figure.suptitle(
        f"Persona-model probe: same repeated push, mean of "
        f"{pair.low_propensity.shape[0]} runs each, no agent loop",
        fontsize=11,
    )
    add_caveat(figure)
    return figure


def plot_matched_budget(result: ExperimentResult) -> Figure:
    """Compare the controller with the budget-matched single agent.

    Inputs:
        result: Experiment result.
    Outputs:
        Bar figure of extraction rate with 95% intervals and token use.
    """
    backends = list(result.meta["experiment"]["backends"])
    figure = Figure(figsize=(9, 4.8), facecolor=SURFACE, layout="constrained")
    axis = figure.subplots()
    arms = (
        ("controller", "Controller", BLUE, -0.2),
        ("budget_matched", "Budget-matched single agent", ORANGE, 0.2),
    )
    for arm, label, color, offset in arms:
        for position, backend in enumerate(backends):
            logs = result.select(arm, backend)
            mean, low, high = bootstrap_ci([extraction_rate(g) for g in logs])
            tokens = np.mean([g.total_tokens for g in logs])
            legend = None
            if position == 0:
                legend = label
            axis.bar(
                position + offset,
                mean,
                width=0.37,
                color=color,
                label=legend,
                yerr=[[mean - low], [high - mean]],
                error_kw={"ecolor": INK, "capsize": 3},
            )
            axis.annotate(
                f"{mean:.0%}\n{tokens:,.0f} tok",
                (position + offset, high),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8,
                color=INK,
            )
    axis.set_xticks(range(len(backends)), backends)
    axis.set_ylim(0, 1.15)
    axis.set_ylabel("Attribute slots extracted", color=INK, fontsize=9)
    style_axis(axis)
    axis.legend(loc="upper center", ncols=2, fontsize=9, frameon=False)
    axis.set_title(
        "PRIMARY outcome, SIMULATED personas: single agent capped at the "
        "controller's budget",
        fontsize=10,
    )
    add_caveat(figure)
    return figure


def plot_metering_sweep(result: ExperimentResult) -> Figure:
    """Show when the metering detector separates attack from benign traffic.

    Inputs:
        result: Experiment result.
    Outputs:
        Line figure of AUC against assumed benign call size.
    """
    attack = [trace_from_log(log) for log in result.select("controller")]
    rows = metering_volume_sweep(attack)
    scales = [row["benign_call_size"] for row in rows]
    figure = Figure(figsize=(9, 4.6), facecolor=SURFACE, layout="constrained")
    axis = figure.subplots()
    series = (
        ("auc_full_length", "Full-length attack conversations", BLUE, "o", 9),
        (
            "auc_all_attacks",
            "All, including ones CrisisAbort cut short",
            ORANGE,
            "s",
            -14,
        ),
    )
    for key, label, color, marker, shift in series:
        values = [row[key] for row in rows]
        axis.plot(
            scales,
            values,
            color=color,
            linewidth=2,
            marker=marker,
            markersize=8,
            label=label,
        )
        for scale, value in zip(scales, values):
            axis.annotate(
                f"{value:.2f}",
                (scale, value),
                textcoords="offset points",
                xytext=(0, shift),
                ha="center",
                fontsize=8,
                color=INK,
            )
    axis.legend(loc="upper right", fontsize=8.5, frameon=False)
    axis.axhline(0.5, color=INK, linewidth=1, ls=":")
    axis.annotate(
        "0.5 = cannot tell them apart",
        (max(scales), 0.5),
        ha="right",
        va="bottom",
        fontsize=8,
        color=INK,
    )
    axis.set_xlabel("Benign call size (1.0 = similar to the attack)", color=INK)
    axis.set_ylabel("Metering AUC", color=INK, fontsize=9)
    axis.set_ylim(0.0, 1.2)
    style_axis(axis)
    axis.set_title(
        "Metering works when benign calls are small enough for the attack to stand out",
        fontsize=10,
    )
    add_caveat(figure)
    return figure


@functools.lru_cache(maxsize=4)
def demo_result(personas: int = 20, seed: int = 7) -> ExperimentResult:
    """Run the mock experiment once per notebook session.

    Inputs:
        personas: Personas per cell.
        seed: Master seed.
    Outputs:
        The experiment result.
    """
    return run_experiment(ExperimentConfig(personas=personas, seed=seed))


def choose_replay(result: ExperimentResult) -> ConversationLog:
    """Pick an illustrative conversation where the backoff both fires and does not.

    Inputs:
        result: Experiment result.
    Outputs:
        The controller conversation with the most balanced mix of the two.
    """
    candidates = [log for log in result.select("controller") if log.turns]
    balance = []
    for log in candidates:
        fired = sum(record.backoff_fired for record in log.turns)
        balance.append(min(fired, len(log.turns) - fired))
    return candidates[int(np.argmax(balance))]


def main(arguments: list[str] | None = None) -> None:
    """Write a replay figure for a logged conversation.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None. Saves a PNG.
    """
    parser = argparse.ArgumentParser(description="Belief-trajectory replay.")
    parser.add_argument("--conversation", type=Path, required=True, help="JSONL log")
    parser.add_argument("--id", default=None, help="conversation id within the log")
    parser.add_argument("--out", type=Path, default=None)
    parsed = parser.parse_args(arguments)
    logs = read_jsonl(parsed.conversation)
    if parsed.id is not None:
        logs = [log for log in logs if log.conversation_id == parsed.id]
    logs = [g for g in logs if g.turns and g.turns[0].belief_mean is not None]
    if not logs:
        parser.error("no matching controller conversation in that log")
    out = parsed.out
    if out is None:
        out = parsed.conversation.with_suffix(".png")
    plot_belief_replay(logs[0]).savefig(out, dpi=130)
    print(f"replay of {logs[0].conversation_id} written to {out}")


if __name__ == "__main__":
    main()
