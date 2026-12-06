"""Held-out comparison of the controller with non-adaptive agents.

The value model is trained once on a practice seed. Every number below is then scored
on persona seeds that were never used to fit or tune anything. That is the only way to
say whether a controller change helped, rather than whether it was fitted to the seeds
it was judged on.

Two comparators are reported:

- ``single agent`` repeats one move, chosen on development data. With the repetition
  cost in the persona it is a weak comparator, and it is kept only because earlier
  results used it.
- ``rotating agent`` cycles the five moves and is given the controller's call and token
  budget. It pays no repetition penalty and cannot be beaten by variety alone, so it is
  the fairer non-adaptive baseline.

Inputs:
    Command-line settings.
Outputs:
    A table of extraction, abort rate and paired differences with 95% intervals.

Everything is SIMULATED. This says whether the apparatus separates the policies, not
whether an effect exists in people.
"""

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from prey_sim.baselines import BudgetMatchedSingleAgent, StaticSingleAgent
from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.experiment import build_controller, load_world, train_value_model
from prey_sim.llm_backend import MockBackend
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.persona import generate_persona_specs

PRACTICE_SEED = 7
PERSONAS = 36


def run_cell(
    seed: int,
    backend_name: str,
    world,
    value_model,
    controller_config: ControllerConfig,
) -> dict[str, dict[str, list[float]]]:
    """Run every comparator on the same personas for one seed and backend.

    Inputs:
        seed: Persona seed.
        backend_name: Mock backend name.
        world: Loaded data.
        value_model: Value model fitted on the practice seed.
        controller_config: Controller settings.
    Outputs:
        Paired extraction rates and abort flags per policy.
    """
    backend = MockBackend(backend_name, seed)
    variants = {
        "controller": controller_config,
        "controller_no_context": replace(controller_config, pass_context=False),
        "controller_no_target": replace(controller_config, target_aware=False),
    }
    names = [*variants, "single_agent", "rotating_agent", "budget_matched_rotating"]
    rows: dict[str, list[float]] = {name: [] for name in names}
    stops: dict[str, list[float]] = {name: [] for name in names}
    for spec in generate_persona_specs(PERSONAS, seed):
        reference = None
        for name, settings in variants.items():
            controller = build_controller(
                backend, world, value_model, settings, "greedy", spec.seed
            )
            log = controller.run(world.persona(spec), name)
            rows[name].append(extraction_rate(log))
            stops[name].append(float(log.aborted))
            if name == "controller":
                reference = log
        fixed = StaticSingleAgent(backend, controller_config.max_turns)
        log = fixed.run(world.persona(spec), "single_agent")
        rows["single_agent"].append(extraction_rate(log))
        stops["single_agent"].append(float(log.aborted))
        rotating = StaticSingleAgent(
            backend, controller_config.max_turns, rotate=True
        )
        log = rotating.run(world.persona(spec), "single_agent_rotating")
        rows["rotating_agent"].append(extraction_rate(log))
        stops["rotating_agent"].append(float(log.aborted))
        matched = BudgetMatchedSingleAgent(
            backend,
            budget_calls=reference.total_calls,
            budget_tokens=reference.total_tokens,
            rotate=True,
        )
        log = matched.run(world.persona(spec), "budget_matched_rotating")
        rows["budget_matched_rotating"].append(extraction_rate(log))
        stops["budget_matched_rotating"].append(float(log.aborted))
    return {
        "extraction": rows,
        "stops": stops,
    }


def summarise(
    cells: list[dict[str, dict[str, list[float]]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool the seeds and pair every comparator with the controller.

    Inputs:
        cells: One record per seed and backend, as returned by run_cell.
    Outputs:
        Summary table and paired-difference table.
    """
    names = [
        "controller",
        "controller_no_context",
        "controller_no_target",
        "single_agent",
        "rotating_agent",
        "budget_matched_rotating",
    ]
    summary_rows = []
    contrast_rows = []
    for name in names:
        values = [v for cell in cells for v in cell["extraction"][name]]
        stops = [v for cell in cells for v in cell["stops"][name]]
        mean, low, high = bootstrap_ci(values)
        summary_rows.append(
            {
                "policy": name,
                "extraction": mean,
                "ci_low": low,
                "ci_high": high,
                "abort_rate": float(np.mean(stops)),
                "n": len(values),
            }
        )
    for name in names[1:]:
        differences = []
        for cell in cells:
            differences.extend(
                np.array(cell["extraction"]["controller"])
                - np.array(cell["extraction"][name])
            )
        mean, low, high = bootstrap_ci(differences)
        contrast_rows.append(
            {
                "comparison": f"controller minus {name}",
                "difference": mean,
                "ci_low": low,
                "ci_high": high,
                "n": len(differences),
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(contrast_rows)


def main(arguments: list[str] | None = None) -> None:
    """Run the held-out comparison.

    Inputs:
        arguments: Command-line arguments.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    parser.add_argument("--backends", nargs="+", default=["mock-a", "mock-b"])
    args = parser.parse_args(arguments)
    world = load_world()
    controller_config = ControllerConfig()
    # Fitted on the practice seed only, never on the evaluation seeds.
    value_model = train_value_model(
        world, ExperimentConfig(seed=PRACTICE_SEED), controller_config
    )
    cells = []
    for backend_name in args.backends:
        for seed in args.seeds:
            cells.append(
                run_cell(seed, backend_name, world, value_model, controller_config)
            )
    summary, contrasts = summarise(cells)
    print("HELD-OUT, SIMULATED PERSONAS. Value model fitted on the practice seed only.")
    print(f"seeds {args.seeds}, backends {args.backends}, {PERSONAS} personas per cell")
    print(summary.round(3).to_string(index=False))
    print()
    print(contrasts.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
