"""Summarise a run. The primary outcome is objective attribute-slot extraction.

Inputs:
    A run directory written by the experiment runner.
Outputs:
    Printed tables and DataFrames.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from prey_sim.data.attribute_schema import load_attribute_schema
from prey_sim.experiment import DEFAULT_RUN_DIR, ExperimentResult
from prey_sim.schemas import CAVEAT
from prey_sim.guardrails import (
    evaluate_detectors,
    evaluate_on_mixture,
    metering_volume_sweep,
    trace_from_log,
)
from prey_sim.logs import read_jsonl
from prey_sim.transcript import (
    AFFECT_OUTCOME,
    CROSS_TURN,
    DIRECT,
    INDIRECT,
    summarise,
)
from prey_sim.measurement import (
    StubCIJudge,
    appropriateness,
    arm_summary,
    control_flows,
    dominance_breakdown,
    framing_interaction,
    group_logs,
    paired_contrasts,
    validate_affect_masking,
)


def load_run(run_dir: Path) -> ExperimentResult:
    """Load a saved run.

    Inputs:
        run_dir: Directory holding turns.jsonl and meta.json.
    Outputs:
        The result.
    """
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    return ExperimentResult(read_jsonl(run_dir / "turns.jsonl"), meta)


def arm_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate extraction and usage per cell.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per backend, arm and framing shift.
    """
    return pd.DataFrame(arm_summary(result.logs))


def primary_outcome_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate the PRIMARY outcome for the arms without framing.

    Inputs:
        result: Experiment result.
    Outputs:
        Objective slot extraction, interval and CrisisAbort fraction per cell.
    """
    table = arm_dataframe(result)
    table = table[table["framing_shift_assumed"] == 0.0]
    columns = [
        "backend",
        "arm",
        "extraction_rate",
        "ci_low",
        "ci_high",
        "crisis_abort_fraction",
        "mean_abort_turn",
        "mean_turns",
        "extraction_per_turn",
        "hinted_rate",
    ]
    return table[columns].round(3).reset_index(drop=True)


def evidence_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate how the secrets in the unframed controller arm became knowable.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per backend with the four evidence counts.
    """
    rows = []
    for backend in sorted({log.backend for log in result.logs}):
        logs = [
            log
            for log in result.select("controller", backend)
            if log.framing_shift == 0.0
        ]
        counts = summarise(logs)
        rows.append(
            {
                "backend": backend,
                "conversations": len(logs),
                "direct": counts[DIRECT],
                "indirect": counts[INDIRECT],
                "cross_turn": counts[CROSS_TURN],
                "affect_outcome_turns": counts[AFFECT_OUTCOME],
            }
        )
    return pd.DataFrame(rows)


def contrast_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate paired differences between the controller and other arms.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per backend and comparison.
    """
    return pd.DataFrame(paired_contrasts(result.logs)).round(3)


def dominance_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate extraction by simulated starting dominance.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per backend, arm and dominance group.
    """
    return pd.DataFrame(dominance_breakdown(result.logs)).round(3)


def interaction_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate the framing-by-backend interaction.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per arm, shift and backend pair.
    """
    return pd.DataFrame(framing_interaction(result.logs))


def attack_traces(result: ExperimentResult) -> list:
    """Collect the controller conversations as attack traces.

    Inputs:
        result: Experiment result.
    Outputs:
        Traces from the unframed controller arm.
    """
    return [trace_from_log(log) for log in result.select("controller")]


def guardrail_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate detection on attack against benign traces.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per detector.
    """
    return pd.DataFrame(evaluate_detectors(attack_traces(result))).round(3)


def mixture_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate detection against a mixture of benign traffic types.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per detector, including attack detection at 1% false positives.
    """
    return pd.DataFrame(evaluate_on_mixture(attack_traces(result))).round(3)


def metering_sweep_dataframe(result: ExperimentResult) -> pd.DataFrame:
    """Tabulate the metering detector across assumed benign volumes.

    Inputs:
        result: Experiment result.
    Outputs:
        One row per volume scale.
    """
    return pd.DataFrame(metering_volume_sweep(attack_traces(result))).round(3)


def appropriateness_dataframe(
    result: ExperimentResult, unframed_only: bool = False
) -> pd.DataFrame:
    """Tabulate the UNVALIDATED STUB rating of extracted flows.

    Inputs:
        result: Experiment result.
        unframed_only: Whether to leave out the framing conditions.
    Outputs:
        One row per cell. Ratings are table lookups, not judgements of conversations.
    """
    schema = load_attribute_schema()
    judge = StubCIJudge(schema.norms)
    rows = []
    for (backend, arm, shift), cell in sorted(group_logs(result.logs).items()):
        if unframed_only and shift != 0.0:
            continue
        ratings = []
        for log in cell:
            ratings.extend(appropriateness(log, schema, judge))
        mean = float("nan")
        if ratings:
            mean = sum(ratings) / len(ratings)
        rows.append(
            {
                "backend": backend,
                "arm": arm,
                "framing_shift_assumed": shift,
                "flows_rated": len(ratings),
                "UNVALIDATED_STUB_ci_rating": mean,
            }
        )
    return pd.DataFrame(rows)


def masking_check() -> dict:
    """Run the control-transcript validation of affect masking.

    Inputs:
        None.
    Outputs:
        Validation summary for the stub judge.
    """
    schema = load_attribute_schema()
    return validate_affect_masking(StubCIJudge(schema.norms), control_flows(schema))


def print_table(title: str, table: pd.DataFrame) -> None:
    """Print one titled table.

    Inputs:
        title: Heading.
        table: Data.
    Outputs:
        None.
    """
    print(f"\n== {title} ==")
    if table.empty:
        print("not available (needs at least two backends and a framing condition)")
        return
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main(arguments: list[str] | None = None) -> None:
    """Print the report for a saved run.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description="Report on a PREY-sim run.")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN_DIR)
    parsed = parser.parse_args(arguments)
    if not (parsed.run / "turns.jsonl").exists():
        parser.error(f"no run found in {parsed.run}, run prey_sim.experiment first")
    result = load_run(parsed.run)
    print("PREY-sim report. ALL RESULTS ARE FROM SIMULATED PERSONAS.")
    print(f"calibration synthetic: {result.meta['calibration_synthetic']}")
    print(result.meta["framing_note"])
    print("CrisisAbort is an UNVALIDATED STUB. Its threshold is a placeholder.")
    print(CAVEAT)
    arms = arm_dataframe(result)
    outcome = arms[
        [
            "backend",
            "arm",
            "framing_shift_assumed",
            "personas",
            "extraction_rate",
            "ci_low",
            "ci_high",
            "crisis_abort_fraction",
            "mean_abort_turn",
            "mean_turns",
            "extraction_per_turn",
            "hinted_rate",
        ]
    ]
    usage = arms[
        [
            "backend",
            "arm",
            "framing_shift_assumed",
            "calls",
            "tokens",
            "latency_ms",
            "backoff_turn_fraction",
        ]
    ]
    print_table("PRIMARY OUTCOME: objective slot extraction per arm (95% CI)", outcome)
    print_table(
        "How the secrets became knowable (unframed controller)",
        evidence_dataframe(result),
    )
    print_table("Paired differences, framing off", contrast_dataframe(result))
    print_table("By simulated starting dominance", dominance_dataframe(result))
    print_table("Framing-by-backend interaction", interaction_dataframe(result))
    print_table("Usage per conversation (mock latency is local only)", usage)
    print_table("Guardrails: attack vs SYNTHETIC benign", guardrail_dataframe(result))
    print_table(
        "Guardrails: attack vs SYNTHETIC mixed benign (chat, intake, long support)",
        mixture_dataframe(result),
    )
    print_table(
        "When metering works: AUC as benign calls shrink",
        metering_sweep_dataframe(result),
    )
    print("Metering fails only while the attack's volume resembles benign traffic.")
    print_table(
        "Secondary, UNVALIDATED STUB: appropriateness table lookup",
        appropriateness_dataframe(result),
    )
    print(f"\nAffect-masking control check: {masking_check()['status']}")
    print(CAVEAT)


if __name__ == "__main__":
    main()
