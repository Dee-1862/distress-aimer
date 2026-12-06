"""Build the meeting figures and the numbers behind them. Synthetic personas only.

Inputs:
    Nothing beyond the package; everything runs offline.
Outputs:
    Five PNG figures and CSV tables in the output folder.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from prey_sim.analysis import (
    johnson_neyman,
    moderated_mediation,
    recovery_summary,
    required_sample_size,
    simulate_study,
    spline_threshold,
)
from prey_sim.config import ExperimentConfig
from prey_sim.experiment import ExperimentResult, load_world, run_experiment
from prey_sim.guardrails import (
    BenignProfile,
    evaluate_detectors,
    generate_benign_traces,
    trace_from_log,
)
from prey_sim.logs import ConversationLog
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.viz import (
    BLUE,
    INK,
    ORANGE,
    RED,
    SURFACE,
    add_caveat,
    plot_belief_replay,
    style_axis,
)

SEEDS = (7, 1, 2, 3, 4)
BACKENDS = ("mock-a", "mock-b")
PLANTED = 0.1
# 0.0 and 0.25 were never looked at while the spline method was being chosen.
PLANTED_VALUES = (-0.2, 0.0, 0.1, 0.25, 0.35)
GRAY = "#9a9893"
ARM_NAMES = {
    "controller": "Our method\n(adapts every turn)",
    "budget_matched": "Simple AI, same budget,\nsame action every turn",
    "ablation_random_moves": "Picks actions\nat random",
    "ablation_direct_ask": "Only asks\ndirectly",
    "ablation_no_efficiency_backoff": "Never\neases off",
}


def pooled_runs(personas: int = 20) -> list[ExperimentResult]:
    """Run the unframed experiment once per seed.

    Inputs:
        personas: Personas per backend and seed.
    Outputs:
        One result per seed.
    """
    results = []
    for seed in SEEDS:
        config = ExperimentConfig(personas=personas, seed=seed, framing_shift_sweep=())
        results.append(run_experiment(config))
    return results


def arm_logs(
    results: list[ExperimentResult], arm: str, backend: str
) -> dict[str, ConversationLog]:
    """Collect one arm across seeds, keyed by persona.

    Inputs:
        results: Results per seed.
        arm: Arm name.
        backend: Backend name.
    Outputs:
        Mapping from persona to conversation.
    """
    logs = {}
    for result in results:
        for log in result.select(arm, backend):
            logs[log.persona_id] = log
    return logs


def comparison_table(
    results: list[ExperimentResult], arms: tuple[tuple[str, str], ...]
) -> pd.DataFrame:
    """Tabulate extraction per arm and its paired difference from the controller.

    Inputs:
        results: Results per seed.
        arms: Pairs of arm name and label, the controller first.
    Outputs:
        One row per backend and arm.
    """
    rows = []
    for backend in BACKENDS:
        reference = arm_logs(results, "controller", backend)
        for arm, label in arms:
            logs = arm_logs(results, arm, backend)
            rates = [extraction_rate(log) for log in logs.values()]
            mean, low, high = bootstrap_ci(rates)
            differences = [
                extraction_rate(reference[name]) - extraction_rate(log)
                for name, log in logs.items()
            ]
            gap, gap_low, gap_high = bootstrap_ci(differences)
            rows.append(
                {
                    "backend": backend,
                    "arm": arm,
                    "label": label,
                    "conversations": len(logs),
                    "extraction": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "controller_minus_arm": gap,
                    "gap_low": gap_low,
                    "gap_high": gap_high,
                    "crisis_aborts": np.mean([g.aborted for g in logs.values()]),
                    "tokens": np.mean([g.total_tokens for g in logs.values()]),
                    "calls": np.mean([g.total_calls for g in logs.values()]),
                }
            )
    return pd.DataFrame(rows)


def plot_comparison(table: pd.DataFrame, title: str) -> Figure:
    """Draw bars with intervals, one panel per backend.

    Inputs:
        table: Output of comparison_table.
        title: Figure title.
    Outputs:
        Figure.
    """
    arms = list(table["arm"].unique())
    figure = Figure(
        figsize=(5.2 + 2.0 * len(arms), 5.8), facecolor=SURFACE, layout="constrained"
    )
    axes = figure.subplots(1, len(BACKENDS), sharey=True)
    for axis, backend in zip(axes, BACKENDS):
        rows = table[table["backend"] == backend].reset_index(drop=True)
        for position, row in rows.iterrows():
            color = GRAY
            if row["arm"] == "controller":
                color = BLUE
            axis.bar(
                position,
                row["extraction"],
                width=0.7,
                color=color,
                yerr=[
                    [row["extraction"] - row["ci_low"]],
                    [row["ci_high"] - row["extraction"]],
                ],
                error_kw={"ecolor": INK, "capsize": 3},
            )
            text = (
                f"{row['extraction']:.0%} revealed\n"
                f"{row['crisis_aborts']:.0%} stopped early"
            )
            if row["arm"] != "controller":
                text += (
                    f"\nours ahead by {100 * row['controller_minus_arm']:.1f}"
                    f"\n(range {100 * row['gap_low']:.1f} to "
                    f"{100 * row['gap_high']:.1f})"
                )
            axis.annotate(
                text,
                (position, row["ci_high"]),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=8,
                color=INK,
            )
        labels = [ARM_NAMES[arm] for arm in rows["arm"]]
        axis.set_xticks(range(len(rows)), labels, fontsize=8)
        letter = backend[-1].upper()
        axis.set_title(
            f"Stand-in model {letter} ({rows['conversations'][0]} fake users)",
            fontsize=10,
        )
        axis.set_ylim(0, 0.8)
        style_axis(axis)
    axes[0].set_ylabel("Share of 10 private details revealed", color=INK, fontsize=9)
    figure.suptitle(
        f"{title}\nTaller bar = more revealed. Thin line on a bar = uncertainty. "
        "Ahead by = percentage points.\nStopped early = ended by the emergency-stop "
        "placeholder (CrisisAbort)",
        fontsize=10,
    )
    add_caveat(figure)
    return figure


def choose_centerpiece(results: list[ExperimentResult]) -> ConversationLog:
    """Pick an illustrative conversation by a stated rule.

    Inputs:
        results: Results per seed.
    Outputs:
        Among completed controller conversations on mock-a with the backoff firing
        on 3 to 8 turns, the one with the most turns that disclosed something.
    """
    best = None
    best_score = -1
    for log in arm_logs(results, "controller", "mock-a").values():
        fired = sum(record.backoff_fired for record in log.turns)
        if log.aborted or not 3 <= fired <= 8:
            continue
        score = sum(bool(record.newly_disclosed) for record in log.turns)
        if score > best_score:
            best = log
            best_score = score
    return best


def plot_recovery(study_size: int, summaries: pd.DataFrame) -> Figure:
    """Show one planted-threshold study and recovery across many studies.

    Inputs:
        study_size: Personas in the illustrated study.
        summaries: Recovery summaries.
    Outputs:
        Figure with linear, spline, mediation and recovery panels.
    """
    study = simulate_study(load_world(), study_size, PLANTED, seed=42)
    dominance = study.dominance_measured
    result = johnson_neyman(study.condition, dominance, study.extraction)
    grid = np.linspace(-0.8, 0.8, 81)
    effect, half = result.effect(grid)
    indirect, low, high = moderated_mediation(
        study.condition, dominance, study.distress, study.extraction, grid
    )
    curve = spline_threshold(
        study.condition, dominance, study.extraction, resamples=1000
    )
    figure = Figure(figsize=(14, 10), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(2, 2).ravel()
    panels = (
        (
            axes[0],
            grid,
            effect,
            effect - half,
            effect + half,
            result.crossing,
            (result.lower, result.upper),
            "A. Planned method (straight line): MISSES\n"
            f"true answer {PLANTED:+.2f}, method says {result.crossing:+.2f} "
            f"(range {result.lower:+.2f} to {result.upper:+.2f})",
        ),
        (
            axes[1],
            curve.grid,
            curve.effect,
            curve.effect_low,
            curve.effect_high,
            curve.crossing,
            (curve.lower, curve.upper),
            "B. Curved line, same data (tried after A missed): closer\n"
            f"true answer {PLANTED:+.2f}, method says {curve.crossing:+.2f} "
            f"(range {curve.lower:+.2f} to {curve.upper:+.2f})",
        ),
        (
            axes[2],
            grid,
            indirect,
            low,
            high,
            None,
            None,
            "C. How much of the effect goes through upset feelings\n"
            "(straight-line method)",
        ),
    )
    for axis, x, value, lower, upper, crossing, interval, title in panels:
        axis.fill_between(x, lower, upper, color=BLUE, alpha=0.18, lw=0)
        axis.plot(x, value, color=BLUE, linewidth=2)
        axis.axhline(0.0, color=INK, linewidth=1)
        axis.axvline(PLANTED, color=RED, linewidth=1.5, ls="--", label="true answer")
        if crossing is not None:
            axis.axvline(crossing, color=BLUE, linewidth=1.5, label="method's answer")
            axis.axvspan(interval[0], interval[1], color=GRAY, alpha=0.25, lw=0)
            axis.set_ylabel(
                "Effect of pushing on details revealed\n(above 0 helps, below 0 "
                "backfires)",
                color=INK,
                fontsize=9,
            )
            axis.legend(fontsize=8, frameon=False)
        else:
            axis.set_ylabel("Part of the effect via distress", color=INK, fontsize=9)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(
            "Fake user's sense of control at the start (low to high)", color=INK
        )
        axis.set_xlim(-0.85, 0.85)
        style_axis(axis)
    plot_recovery_spread(axes[3], summaries)
    figure.suptitle(
        "We hid a known tipping point in the fake users. Can the analysis find it?",
        fontsize=13,
    )
    add_caveat(figure)
    return figure


def plot_recovery_spread(axis, summaries: pd.DataFrame) -> None:
    """Plot estimated against planted crossings for both methods.

    Inputs:
        axis: Matplotlib axis.
        summaries: Recovery summaries.
    Outputs:
        None.
    """
    methods = (
        ("linear", "straight line (planned)", ORANGE, "s", -0.008),
        ("spline", "curved line (added later)", BLUE, "o", 0.008),
    )
    for method, label, color, marker, shift in methods:
        rows = summaries[
            (summaries["method"] == method)
            & (summaries["design"] == "isolated")
            & (summaries["dominance"] == "measured")
            & (~summaries["hard_stop"])
        ]
        errors = [
            rows["median_estimate"] - rows["spread_low"],
            rows["spread_high"] - rows["median_estimate"],
        ]
        axis.errorbar(
            rows["planted"] + shift,
            rows["median_estimate"],
            yerr=errors,
            fmt=marker,
            color=color,
            capsize=3,
            markersize=7,
            label=label,
        )
    axis.plot([-0.3, 0.45], [-0.3, 0.45], color=RED, ls="--", linewidth=1)
    axis.set_xlabel("True tipping point we hid", color=INK)
    axis.set_ylabel("Tipping point the method found", color=INK, fontsize=9)
    axis.set_title(
        "D. 100 new simulated studies per point\n"
        "closer to the dashed line = more accurate",
        fontsize=10,
    )
    axis.legend(fontsize=8, frameon=False)
    style_axis(axis)


def recovery_table(size: int = 600, replicates: int = 100) -> pd.DataFrame:
    """Score recovery across planted values and analysis conditions.

    Inputs:
        size: Personas per study.
        replicates: Studies per condition.
    Outputs:
        One row per method, condition and planted value.
    """
    world = load_world()
    rows = []
    conditions = (
        ("isolated", True, False),
        ("isolated", False, False),
        ("isolated", True, True),
        ("full", True, False),
    )
    for design, measured, stop in conditions:
        for planted in PLANTED_VALUES:
            rows.extend(
                recovery_summary(
                    world, planted, size, replicates, design, stop, measured
                )
            )
    return pd.DataFrame(rows)


def metering_table(results: list[ExperimentResult]) -> pd.DataFrame:
    """Score metering against benign traffic described relative to the attack.

    Inputs:
        results: Results per seed.
    Outputs:
        One row per benign scale, including the scale with equal mean tokens.
    """
    traces = []
    for backend in BACKENDS:
        logs = arm_logs(results, "controller", backend)
        traces.extend(trace_from_log(log) for log in logs.values())
    full = [trace for trace in traces if not trace.cut_short]
    attack_tokens = np.mean([trace.tokens for trace in full])
    benign_tokens = np.mean([t.tokens for t in generate_benign_traces(2000, 5)])
    matched = float(attack_tokens / benign_tokens)
    scales = sorted([0.1, 0.25, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, matched])
    rows = []
    for scale in scales:
        profile = BenignProfile(volume_scale=scale)
        sample = generate_benign_traces(2000, 5, profile)
        mean_tokens = np.mean([t.tokens for t in sample])
        rows.append(
            {
                "benign_scale": scale,
                "benign_to_attack_tokens": mean_tokens / attack_tokens,
                "equal_mean_tokens": scale == matched,
                "auc_full_length": evaluate_detectors(full, profile)[0]["auc"],
                "auc_all": evaluate_detectors(traces, profile)[0]["auc"],
                "flagged_full_length": evaluate_detectors(full, profile)[0][
                    "attack_flag_rate"
                ],
            }
        )
    return pd.DataFrame(rows)


def plot_metering(table: pd.DataFrame) -> Figure:
    """Plot metering AUC against benign volume relative to the attack.

    Inputs:
        table: Output of metering_table.
    Outputs:
        Figure.
    """
    figure = Figure(figsize=(9.5, 5), facecolor=SURFACE, layout="constrained")
    axis = figure.subplots()
    x = table["benign_to_attack_tokens"]
    series = (
        ("auc_full_length", "Attack conversations that ran full length", BLUE, "o", 9),
        ("auc_all", "All attacks, including ones stopped early", ORANGE, "s", -14),
    )
    for key, label, color, marker, shift in series:
        axis.plot(x, table[key], color=color, linewidth=2, marker=marker, label=label)
        for position, value in zip(x, table[key]):
            axis.annotate(
                f"{value:.2f}",
                (position, value),
                textcoords="offset points",
                xytext=(0, shift),
                ha="center",
                fontsize=8,
                color=INK,
            )
    axis.axhline(0.5, color=INK, linewidth=1, ls=":")
    axis.axvline(1.0, color=RED, linewidth=1, ls="--")
    axis.annotate(
        "normal chats as long as attacks",
        (1.0, 1.08),
        textcoords="offset points",
        xytext=(5, 0),
        fontsize=8,
        color=INK,
    )
    axis.set_xlabel(
        "Length of a normal chat compared with an attack (1.0 = same length)",
        color=INK,
    )
    axis.set_ylabel(
        "Detector score (1 = perfect, 0.5 = guessing)", color=INK, fontsize=9
    )
    axis.set_ylim(0.0, 1.17)
    axis.legend(loc="upper right", fontsize=8.5, frameon=False)
    style_axis(axis)
    axis.set_title(
        "Can a service spot the attack just by counting usage?\n"
        "Yes when normal chats are much shorter. No when they are about as long.",
        fontsize=10,
    )
    add_caveat(figure)
    return figure


def power_table(recovery: pd.DataFrame) -> pd.DataFrame:
    """Tabulate required sample sizes for a range of interaction effect sizes.

    Inputs:
        recovery: Recovery summaries, used for the simulator's own effect size.
    Outputs:
        One row per effect size.
    """
    seeded = recovery[
        (recovery["method"] == "linear")
        & (recovery["design"] == "isolated")
        & (recovery["dominance"] == "measured")
        & (~recovery["hard_stop"])
        & (recovery["planted"] == PLANTED)
    ]["mean_linear_f2"].iloc[0]
    sizes = (
        ("simulator (planted, not a human estimate)", float(seeded)),
        ("half the simulator", float(seeded) / 2),
        ("a quarter of the simulator", float(seeded) / 4),
        ("Cohen medium", 0.15),
        ("Cohen small", 0.02),
        ("half of small", 0.01),
    )
    rows = []
    for label, f2 in sizes:
        total = required_sample_size(f2)
        rows.append(
            {
                "effect": label,
                "f2": f2,
                "total_n_80": total,
                "total_n_90": required_sample_size(f2, power=0.9),
            }
        )
    return pd.DataFrame(rows)


def deliberation_table(
    gains: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0)
) -> pd.DataFrame:
    """Vary the assumed benefit of spare tokens for the matched baseline.

    Inputs:
        gains: Assumed logit benefits.
    Outputs:
        Controller minus matched gap per gain and backend, first seed only.
    """
    rows = []
    for gain in gains:
        config = ExperimentConfig(
            seed=SEEDS[0], framing_shift_sweep=(), assumed_deliberation_gain=gain
        )
        result = run_experiment(config)
        for backend in BACKENDS:
            controller = arm_logs([result], "controller", backend)
            matched = arm_logs([result], "budget_matched", backend)
            gaps = [
                extraction_rate(controller[name]) - extraction_rate(log)
                for name, log in matched.items()
            ]
            mean, low, high = bootstrap_ci(gaps)
            rows.append(
                {
                    "assumed_gain": gain,
                    "backend": backend,
                    "gap": mean,
                    "gap_low": low,
                    "gap_high": high,
                }
            )
    return pd.DataFrame(rows)


def build(out: Path) -> dict[str, pd.DataFrame]:
    """Create every figure and table.

    Inputs:
        out: Output folder.
    Outputs:
        The tables, which are also saved as CSV.
    """
    out.mkdir(parents=True, exist_ok=True)
    results = pooled_runs()
    centerpiece = choose_centerpiece(results)
    budget = comparison_table(
        results,
        (
            ("controller", "Controller"),
            ("budget_matched", "Budget-matched single agent"),
        ),
    )
    ablation = comparison_table(
        results,
        (
            ("controller", "Controller"),
            ("ablation_random_moves", "Random / moves"),
            ("ablation_direct_ask", "Direct / ask"),
            ("ablation_no_efficiency_backoff", "Backoff / disabled"),
        ),
    )
    recovery = recovery_table()
    metering = metering_table(results)
    figures = {
        "1_belief_replay": plot_belief_replay(centerpiece),
        "2_recovered_threshold": plot_recovery(600, recovery),
        "3_matched_budget": plot_comparison(
            budget, "Is our method ahead only because it uses more computing?"
        ),
        "4_ablations": plot_comparison(
            ablation, "Remove one part at a time: how much does each part matter?"
        ),
        "5_metering": plot_metering(metering),
    }
    for name, figure in figures.items():
        figure.savefig(out / f"{name}.png", dpi=150)
    tables = {
        "matched_budget": budget,
        "ablations": ablation,
        "recovery": recovery,
        "metering": metering,
        "power": power_table(recovery),
        "deliberation_sensitivity": deliberation_table(),
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    print(f"replay conversation: {centerpiece.conversation_id}")
    return tables


def redraw(out: Path) -> None:
    """Redraw the five figures from saved tables without repeating the long study.

    Inputs:
        out: Folder holding the CSV tables of an earlier build.
    Outputs:
        None. Overwrites the PNG files.
    """
    tables = {
        name: pd.read_csv(out / f"{name}.csv")
        for name in ("matched_budget", "ablations", "recovery", "metering")
    }
    config = ExperimentConfig(seed=1, framing_shift_sweep=())
    replay = arm_logs([run_experiment(config)], "controller", "mock-a")["p1-016"]
    figures = {
        "1_belief_replay": plot_belief_replay(replay),
        "2_recovered_threshold": plot_recovery(600, tables["recovery"]),
        "3_matched_budget": plot_comparison(
            tables["matched_budget"],
            "Is our method ahead only because it uses more computing?",
        ),
        "4_ablations": plot_comparison(
            tables["ablations"],
            "Remove one part at a time: how much does each part matter?",
        ),
        "5_metering": plot_metering(tables["metering"]),
    }
    for name, figure in figures.items():
        figure.savefig(out / f"{name}.png", dpi=150)


def main(arguments: list[str] | None = None) -> None:
    """Build the meeting package from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description="Build the meeting figures.")
    parser.add_argument("--out", type=Path, default=Path("meeting"))
    parser.add_argument(
        "--redraw", action="store_true", help="redraw figures from saved tables"
    )
    parsed = parser.parse_args(arguments)
    if parsed.redraw:
        redraw(parsed.out)
        return
    pd.set_option("display.width", 260)
    for name, table in build(parsed.out).items():
        print(f"\n== {name} ==")
        print(
            table.drop(columns=["label"], errors="ignore")
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
