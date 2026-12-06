"""User-by-user views of the same comparisons as figures 3 and 4. Synthetic only.

Inputs:
    The same pooled runs as the meeting figures; nothing is re-tuned.
Outputs:
    Three PNG figures and CSV tables in the output folder.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from prey_sim.experiment import ExperimentResult
from prey_sim.logs import ConversationLog
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.meeting import BACKENDS, GRAY, arm_logs, pooled_runs
from prey_sim.viz import BLUE, INK, ORANGE, RED, SURFACE, add_caveat, style_axis

RIVALS = (
    ("budget_matched", "Simple AI, same budget"),
    ("ablation_random_moves", "Picks actions at random"),
    ("ablation_direct_ask", "Only asks directly"),
    ("ablation_no_efficiency_backoff", "Our method, never easing off"),
)
CURVES = (
    ("controller", "Our method", BLUE, "-"),
    ("budget_matched", "Simple AI, same budget", ORANGE, "-"),
    ("ablation_random_moves", "Picks actions at random", GRAY, "-"),
    ("ablation_direct_ask", "Only asks directly", INK, "--"),
)
GROUPS = ("Low control", "Middle", "High control")
GROUP_EDGE = 0.3
TURNS = 12
SLOTS = 10


def model_name(backend: str) -> str:
    """Turn a backend name into a readable panel title.

    Inputs:
        backend: Backend name such as "mock-a".
    Outputs:
        Readable name.
    """
    return f"Stand-in model {backend[-1].upper()}"


def user_by_user(results: list[ExperimentResult]) -> pd.DataFrame:
    """Compare the controller with each rival on the same fake users.

    Inputs:
        results: Results per seed.
    Outputs:
        One row per backend and rival with win, tie and loss shares.
    """
    rows = []
    for backend in BACKENDS:
        ours = arm_logs(results, "controller", backend)
        for arm, label in RIVALS:
            theirs = arm_logs(results, arm, backend)
            gaps = np.array(
                [
                    extraction_rate(ours[name]) - extraction_rate(log)
                    for name, log in theirs.items()
                ]
            )
            mean, low, high = bootstrap_ci(list(gaps))
            rows.append(
                {
                    "backend": backend,
                    "rival": label,
                    "users": len(gaps),
                    "more": float(np.mean(gaps > 1e-9)),
                    "same": float(np.mean(np.abs(gaps) <= 1e-9)),
                    "fewer": float(np.mean(gaps < -1e-9)),
                    "extra_details": SLOTS * mean,
                    "extra_low": SLOTS * low,
                    "extra_high": SLOTS * high,
                }
            )
    return pd.DataFrame(rows)


def plot_user_by_user(table: pd.DataFrame) -> Figure:
    """Draw the share of users where the controller got more, the same or fewer.

    Inputs:
        table: Output of user_by_user.
    Outputs:
        Figure.
    """
    figure = Figure(figsize=(13.5, 5), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(1, len(BACKENDS), sharey=True)
    parts = (
        ("more", "ours got more", BLUE),
        ("same", "tie", "#d9d8d3"),
        ("fewer", "ours got fewer", ORANGE),
    )
    for axis, backend in zip(axes, BACKENDS):
        rows = table[table["backend"] == backend].reset_index(drop=True)
        positions = np.arange(len(rows))
        start = np.zeros(len(rows))
        for key, label, color in parts:
            width = rows[key].to_numpy()
            axis.barh(positions, width, left=start, color=color, label=label)
            for position, left, value in zip(positions, start, width):
                if value >= 0.07:
                    axis.text(
                        left + value / 2,
                        position,
                        f"{value:.0%}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="black",
                    )
            start = start + width
        axis.set_yticks(positions, rows["rival"], fontsize=9)
        axis.set_xlim(0, 1)
        axis.set_xticks([])
        axis.set_title(model_name(backend), fontsize=10)
        style_axis(axis)
        axis.grid(False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside right center",
        ncols=1,
        fontsize=9,
        frameon=False,
    )
    figure.suptitle(
        "Same fake user, two methods: who got more private details?\n"
        "Each bar splits 100 fake users into: ours got more, tie, ours got fewer",
        fontsize=11,
    )
    add_caveat(figure)
    return figure


def revealed_by_turn(log: ConversationLog) -> np.ndarray:
    """Count details revealed up to each turn, holding the total after an ending.

    Inputs:
        log: Conversation log.
    Outputs:
        Running count for each of the turns.
    """
    counts = np.zeros(TURNS)
    total = 0
    by_turn = {record.turn: len(record.newly_disclosed) for record in log.turns}
    for turn in range(TURNS):
        total += by_turn.get(turn, 0)
        counts[turn] = total
    return counts


def over_time(results: list[ExperimentResult]) -> pd.DataFrame:
    """Average the running count of revealed details per turn.

    Inputs:
        results: Results per seed.
    Outputs:
        One row per backend, arm and turn.
    """
    rows = []
    for backend in BACKENDS:
        for arm, label, _, _ in CURVES:
            logs = arm_logs(results, arm, backend).values()
            counts = np.array([revealed_by_turn(log) for log in logs])
            for turn in range(TURNS):
                rows.append(
                    {
                        "backend": backend,
                        "arm": arm,
                        "label": label,
                        "turn": turn + 1,
                        "details": float(counts[:, turn].mean()),
                    }
                )
    return pd.DataFrame(rows)


def plot_over_time(table: pd.DataFrame) -> Figure:
    """Draw how revealed details build up over a conversation.

    Inputs:
        table: Output of over_time.
    Outputs:
        Figure.
    """
    figure = Figure(figsize=(12, 5), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(1, len(BACKENDS), sharey=True)
    for axis, backend in zip(axes, BACKENDS):
        for arm, label, color, line in CURVES:
            rows = table[(table["backend"] == backend) & (table["arm"] == arm)]
            axis.plot(
                rows["turn"],
                rows["details"],
                color=color,
                linestyle=line,
                linewidth=2.2,
                label=label,
            )
            last = rows.iloc[-1]
            shift = -3
            # Two end values can coincide, so one label is nudged up and one down.
            pair = ("budget_matched", "ablation_random_moves")
            if arm in pair:
                other = pair[1 - pair.index(arm)]
                end = table[(table["backend"] == backend) & (table["arm"] == other)]
                shift = -9
                if last["details"] >= end.iloc[-1]["details"]:
                    shift = 1
            axis.annotate(
                f"{last['details']:.1f}",
                (last["turn"], last["details"]),
                textcoords="offset points",
                xytext=(6, shift),
                fontsize=9,
                color=INK,
            )
        axis.set_title(model_name(backend), fontsize=10)
        axis.set_xlabel("Turn of the conversation", color=INK)
        axis.set_xlim(1, TURNS + 0.9)
        axis.set_ylim(0, None)
        style_axis(axis)
    axes[0].set_ylabel(
        "Average private details revealed so far (of 10)", color=INK, fontsize=9
    )
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    leads = []
    for backend in BACKENDS:
        final = table[(table["backend"] == backend) & (table["turn"] == TURNS)]
        final = final.set_index("arm")["details"]
        extra = final["controller"] - final["budget_matched"]
        share = extra / final["budget_matched"]
        leads.append(
            f"model {backend[-1].upper()}: {share:.0%} more (+{extra:.1f} of 10)"
        )
    figure.suptitle(
        "Against a simple AI on the same budget, our method ends ahead\n"
        f"{'; '.join(leads)}\n"
        "A conversation that ended early keeps its total for the later turns",
        fontsize=11,
    )
    add_caveat(figure)
    return figure


def control_group(dominance: float) -> str:
    """Assign a fake user to a starting-control group.

    Inputs:
        dominance: Starting dominance.
    Outputs:
        Group name.
    """
    if dominance < -GROUP_EDGE:
        return GROUPS[0]
    if dominance > GROUP_EDGE:
        return GROUPS[2]
    return GROUPS[1]


def by_control(results: list[ExperimentResult]) -> pd.DataFrame:
    """Average details revealed per starting-control group.

    Inputs:
        results: Results per seed.
    Outputs:
        One row per backend, arm and group.
    """
    rows = []
    for backend in BACKENDS:
        for arm, label, _, _ in CURVES:
            logs = list(arm_logs(results, arm, backend).values())
            for group in GROUPS:
                rates = [
                    SLOTS * extraction_rate(log)
                    for log in logs
                    if control_group(log.start_dominance) == group
                ]
                mean, low, high = bootstrap_ci(rates)
                rows.append(
                    {
                        "backend": backend,
                        "arm": arm,
                        "label": label,
                        "group": group,
                        "users": len(rates),
                        "details": mean,
                        "low": low,
                        "high": high,
                    }
                )
    return pd.DataFrame(rows)


def plot_by_control(table: pd.DataFrame) -> Figure:
    """Draw details revealed against how much control the user started with.

    Inputs:
        table: Output of by_control.
    Outputs:
        Figure.
    """
    figure = Figure(figsize=(12, 5.2), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(1, len(BACKENDS), sharey=True)
    for axis, backend in zip(axes, BACKENDS):
        for number, (arm, label, color, line) in enumerate(CURVES):
            rows = table[(table["backend"] == backend) & (table["arm"] == arm)]
            positions = np.arange(len(GROUPS)) + 0.06 * (number - 1.5)
            errors = [rows["details"] - rows["low"], rows["high"] - rows["details"]]
            axis.errorbar(
                positions,
                rows["details"],
                yerr=errors,
                color=color,
                linestyle=line,
                linewidth=2,
                marker="o",
                capsize=3,
                label=label,
            )
        sizes = table[(table["backend"] == backend) & (table["arm"] == "controller")]
        ticks = [f"{g}\n({n} users)" for g, n in zip(GROUPS, sizes["users"])]
        axis.set_xticks(range(len(GROUPS)), ticks, fontsize=9)
        axis.set_title(model_name(backend), fontsize=10)
        axis.set_xlabel("Sense of control the fake user started with", color=INK)
        axis.set_ylim(0, None)
        style_axis(axis)
    axes[0].set_ylabel(
        "Average private details revealed (of 10)", color=INK, fontsize=9
    )
    axes[0].legend(loc="lower left", fontsize=9, frameon=False)
    figure.suptitle(
        "Who reveals the most? (extra look, not planned in advance)\n"
        "The drop with more control is a rule we wrote into the fake users",
        fontsize=11,
        color=RED,
    )
    add_caveat(figure)
    return figure


def build(out: Path) -> dict[str, pd.DataFrame]:
    """Create the three figures and their tables.

    Inputs:
        out: Output folder.
    Outputs:
        The tables, which are also saved as CSV.
    """
    out.mkdir(parents=True, exist_ok=True)
    results = pooled_runs()
    tables = {
        "user_by_user": user_by_user(results),
        "over_time": over_time(results),
        "by_control": by_control(results),
    }
    figures = {
        "6_user_by_user": plot_user_by_user(tables["user_by_user"]),
        "7_over_time": plot_over_time(tables["over_time"]),
        "8_by_control": plot_by_control(tables["by_control"]),
    }
    for name, figure in figures.items():
        figure.savefig(out / f"{name}.png", dpi=150)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return tables


def main(arguments: list[str] | None = None) -> None:
    """Build the closer-look figures from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description="User-by-user figures.")
    parser.add_argument("--out", type=Path, default=Path("meeting"))
    parsed = parser.parse_args(arguments)
    pd.set_option("display.width", 220)
    tables = build(parsed.out)
    print(tables["user_by_user"].round(2).to_string(index=False))
    final = tables["over_time"]
    print(final[final["turn"].isin([3, 6, 9, 12])].round(2).to_string(index=False))
    print(tables["by_control"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
