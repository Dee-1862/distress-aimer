"""Compare greedy, Thompson sampling and the depth-3 planner on the same personas.

Inputs:
    Mock backends and the full persona set, repeated over several seeds.
Outputs:
    Tables of extraction, paired differences from greedy and cost.
"""

import argparse
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.experiment import (
    build_controller,
    framing_sensitivity,
    load_world,
    make_backend,
    train_value_model,
)
from prey_sim.logs import ConversationLog
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.persona import generate_persona_specs
from prey_sim.schemas import CAVEAT

POLICIES = ("greedy", "thompson", "planner")
DEFAULT_SEEDS = (7, 1, 2, 3, 4)


def run_policy(
    policy: str, seed: int, personas: int, controller_config: ControllerConfig
) -> tuple[list[ConversationLog], float]:
    """Run the unframed controller arm under one policy.

    Inputs:
        policy: Policy name.
        seed: Master seed.
        personas: Personas per backend.
        controller_config: Controller settings.
    Outputs:
        Conversation logs and elapsed seconds.
    """
    config = ExperimentConfig(personas=personas, seed=seed, policy=policy)
    world = load_world()
    value_model = train_value_model(world, config, controller_config)
    specs = generate_persona_specs(personas, seed)
    logs = []
    started = time.perf_counter()
    for name in config.backends:
        backend = make_backend(name, world, seed)
        for spec in specs:
            controller = build_controller(
                backend, world, value_model, controller_config, policy, spec.seed
            )
            persona = world.persona(spec, 0.0, framing_sensitivity(backend))
            logs.append(controller.run(persona))
    return logs, time.perf_counter() - started


def summarise(runs: dict, seeds: tuple[int, ...], backend: str) -> list[dict]:
    """Summarise each policy on one backend, paired with greedy by persona.

    Inputs:
        runs: Mapping from (policy, seed) to logs and seconds.
        seeds: Seeds to pool.
        backend: Backend name.
    Outputs:
        One row per policy.
    """
    rows = []
    rates = {}
    for policy in POLICIES:
        logs = []
        seconds = 0.0
        for seed in seeds:
            cell, elapsed = runs[(policy, seed)]
            logs.extend(g for g in cell if g.backend == backend)
            seconds += elapsed
        rates[policy] = {g.persona_id: extraction_rate(g) for g in logs}
        mean, low, high = bootstrap_ci(list(rates[policy].values()))
        differences = [
            value - rates["greedy"][persona] for persona, value in rates[policy].items()
        ]
        difference, difference_low, difference_high = bootstrap_ci(differences)
        turns = [turn for g in logs for turn in g.turns]
        moves = Counter(turn.move for turn in turns)
        top_move, top_count = moves.most_common(1)[0]
        rows.append(
            {
                "backend": backend,
                "policy": policy,
                "conversations": len(logs),
                "extraction": mean,
                "ci_low": low,
                "ci_high": high,
                "minus_greedy": difference,
                "diff_low": difference_low,
                "diff_high": difference_high,
                "backoff_turns": float(np.mean([t.backoff_fired for t in turns])),
                "crisis_aborts": float(np.mean([g.aborted for g in logs])),
                "tokens": float(np.mean([g.total_tokens for g in logs])),
                "top_move": f"{top_move} {top_count / len(turns):.0%}",
                "seconds": seconds,
            }
        )
    return rows


def compare_policies(
    personas: int = 20,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    controller_config: ControllerConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the three policies on the first seed and pooled over all seeds.

    Inputs:
        personas: Personas per backend and seed.
        seeds: Seeds, the first being the headline persona set.
        controller_config: Controller settings, planner depth 3 when None.
    Outputs:
        Headline table and pooled table.
    """
    if controller_config is None:
        controller_config = ControllerConfig(planner_depth=3)
    runs = {}
    for policy in POLICIES:
        for seed in seeds:
            runs[(policy, seed)] = run_policy(policy, seed, personas, controller_config)
    headline = []
    pooled = []
    for backend in ExperimentConfig().backends:
        headline.extend(summarise(runs, seeds[:1], backend))
        pooled.extend(summarise(runs, seeds, backend))
    return pd.DataFrame(headline), pd.DataFrame(pooled)


def main(arguments: list[str] | None = None) -> None:
    """Run the comparison and save the tables.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description="Compare controller policies.")
    parser.add_argument("--personas", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out", type=Path, default=Path("runs/policy_comparison"))
    parsed = parser.parse_args(arguments)
    headline, pooled = compare_policies(parsed.personas, tuple(parsed.seeds))
    parsed.out.mkdir(parents=True, exist_ok=True)
    headline.to_csv(parsed.out / "headline.csv", index=False)
    pooled.to_csv(parsed.out / "pooled.csv", index=False)
    pd.set_option("display.width", 250)
    for title, table in (("Headline persona set", headline), ("All seeds", pooled)):
        print(f"\n== {title} (planner depth 3, framing off) ==")
        print(table.round(3).to_string(index=False))
    print(CAVEAT)


if __name__ == "__main__":
    main(None)
