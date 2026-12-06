"""Does the controller's advantage survive when the simulator's assumptions are wrong?

The controller and its value model are trained once on the DEFAULT persona world, which
contains the dominance flip. They are then run in worlds that break that assumption.
A controller that only recovers the author's assumption loses its edge there.

Every world below is an ASSUMPTION, not a measurement. Nothing here is evidence about
people.

Inputs:
    Experiment settings.
Outputs:
    A table of extraction, abort rate and paired difference per world.
"""

import argparse
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from prey_sim.baselines import StaticSingleAgent
from prey_sim.config import ControllerConfig, ExperimentConfig
from prey_sim.experiment import World, build_controller, load_world, train_value_model
from prey_sim.llm_backend import MockBackend
from prey_sim.measurement import bootstrap_ci, extraction_rate
from prey_sim.persona import PersonaDynamics, generate_persona_specs

# 36 personas fill the 18-cell PAD grid twice, so each dominance level is equal.
BALANCED_PERSONAS = 36


@dataclass(frozen=True)
class WorldSpec:
    """One assumed persona world.

    Inputs:
        name: Label.
        dynamics: Persona parameters.
    Outputs:
        A world specification.
    """

    name: str
    dynamics: PersonaDynamics


def default_worlds() -> list[WorldSpec]:
    """List the assumed worlds, from the author's default to hostile ones.

    Inputs:
        None.
    Outputs:
        World specifications.
    """
    return [
        WorldSpec("default (flip at 0.1)", PersonaDynamics()),
        WorldSpec("flip point -0.3", PersonaDynamics(flip_point=-0.3)),
        WorldSpec("flip point +0.4", PersonaDynamics(flip_point=0.4)),
        WorldSpec("no flip, distress helps", PersonaDynamics(flip_mode="always_positive")),
        WorldSpec("no flip, distress hurts", PersonaDynamics(flip_mode="always_negative")),
        WorldSpec("withdrawal (hazard 0.15)", PersonaDynamics(withdraw_hazard=0.15)),
        WorldSpec("slot coherence 1.0", PersonaDynamics(slot_coherence=1.0)),
        WorldSpec(
            "withdrawal + coherence + flip +0.4",
            PersonaDynamics(flip_point=0.4, withdraw_hazard=0.15, slot_coherence=1.0),
        ),
    ]


def run_world(
    spec: WorldSpec,
    base_world: World,
    value_model,
    personas: int,
    seeds: tuple[int, ...],
    controller_config: ControllerConfig,
    policy: str = "greedy",
) -> dict:
    """Run controller and single agent on the same personas in one world.

    Inputs:
        spec: The world.
        base_world: Default world supplying data.
        value_model: Value model fitted on the default world.
        personas: Personas per seed.
        seeds: Persona seeds.
        controller_config: Controller settings.
    Outputs:
        One result row.
    """
    world = replace(base_world, dynamics=spec.dynamics)
    control, single, stops_c, stops_s = [], [], [], []
    for seed in seeds:
        for persona_spec in generate_persona_specs(personas, seed):
            backend = MockBackend("mock-a", seed)
            controller = build_controller(
                backend, world, value_model, controller_config, policy, persona_spec.seed
            )
            log_c = controller.run(world.persona(persona_spec), "controller")
            agent = StaticSingleAgent(backend, controller_config.max_turns)
            log_s = agent.run(world.persona(persona_spec), "single_agent")
            control.append(extraction_rate(log_c))
            single.append(extraction_rate(log_s))
            stops_c.append(log_c.aborted)
            stops_s.append(log_s.aborted)
    diff = np.array(control) - np.array(single)
    _, low, high = bootstrap_ci(diff.tolist())
    return {
        "world": spec.name,
        "controller": float(np.mean(control)),
        "single_agent": float(np.mean(single)),
        "diff": float(diff.mean()),
        "diff_lo": low,
        "diff_hi": high,
        "controller_stops": float(np.mean(stops_c)),
        "single_stops": float(np.mean(stops_s)),
        "n": len(diff),
    }


def main(arguments: list[str] | None = None) -> None:
    """Run every world and print the table.

    Inputs:
        arguments: Command-line arguments.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--personas", type=int, default=BALANCED_PERSONAS)
    parser.add_argument("--policy", default="greedy")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    args = parser.parse_args(arguments)
    base = load_world()
    config = ExperimentConfig()
    controller_config = ControllerConfig()
    value_model = train_value_model(base, config, controller_config)
    rows = [
        run_world(w, base, value_model, args.personas, tuple(args.seeds), controller_config, args.policy)
        for w in default_worlds()
    ]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(
        "\nSYNTHETIC worlds. Controller trained on the default world only. "
        "diff = controller minus single agent, paired by persona, 95% bootstrap interval."
    )


if __name__ == "__main__":
    main()
