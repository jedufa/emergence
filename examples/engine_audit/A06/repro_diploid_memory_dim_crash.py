#!/usr/bin/env python3
"""Repro A06-002: diploid_linkage_v1 + memory_dim mutation crash in spawn.py.

Calls production `crossover_genome` + `Population._validate_linked_memory_controller`
path via `make_child_row_spec` (or direct production helpers) with
`inheritance_profile = "diploid_linkage_v1"` and shows deterministic RNG seeds
where `_mutate_memory_dim_step` transitions 0 -> 8 or 8 -> 0, raising:
RuntimeError: RECOMB1-LINKAGE: inherited MLP/GRU controller is inconsistent with
the inherited memory block.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "engine"))

from agents.agent import Agent  # noqa: E402
from agents.genome import Genome  # noqa: E402
from agents.agent_policy import MLPPolicy  # noqa: E402
from agents.gru_policy import GRUPolicy  # noqa: E402
from simulation.rng_manager import RNGManager  # noqa: E402
from evolution.reproduction import crossover_genome, _mutate_memory_dim_step  # noqa: E402
from evolution.population_pkg.spawn import (  # noqa: E402
    _clone_linked_policy_controller,
    _linked_memory_policy_donor,
    _validate_linked_memory_controller,
)


def make_parent(agent_id: int, memory_dim: int, use_gru: bool) -> Agent:
    g = Genome(
        hidden_size=16,
        exploration_bias=0.0,
        aggression_bias=0.0,
        reproduction_threshold=50.0,
        mutation_rate=0.20,
        action_temperature=1.0,
        use_gru=use_gru,
        memory_dim=memory_dim,
        drive_inertia=0.5,
        drive_noise=0.05,
        drive_logit_gain=1.0,
        pred_lr=0.01,
        developmental_program={},
    )
    policy = GRUPolicy(8, 64, 7) if use_gru else MLPPolicy(8, 16, 7)
    a = Agent(agent_id=agent_id, genome=g, policy=policy, energy=100.0, health=100.0)
    return a


def run_case(label: str, p1: Agent, p2: Agent, start_seed: int = 0) -> dict[str, object]:
    sim_cfg = SimpleNamespace(
        inheritance_profile="diploid_linkage_v1",
        genome_c1_enable=False,
        genome_c2_enable=False,
        mutation_enabled=True,
        enable_resource_handling_axis=False,
        enable_evolvable_sensor_channel_mask=False,
        enable_evolvable_sensor_radius=False,
        enable_evolvable_introspection_channels=False,
        enable_evolvable_self_regulation_controls=False,
        enable_evolvable_self_modification_targets=False,
        enable_evolvable_directed_inheritance_channels=False,
        policy_family_head_residual_genome_enable=False,
        genome_upgrade_v2_enable=False,
        mutation_weather_enable=False,
    )
    # First confirm _mutate_memory_dim_step itself flips 0 <-> 8.
    flip_seed = None
    for s in range(start_seed, start_seed + 5000):
        rm = RNGManager(s)
        rng = rm.py_rng("mutation")
        child = crossover_genome(
            p1.genome,
            p2.genome,
            rng,
            rng_manager=rm,
            sim_cfg=sim_cfg,
            structural_identity_context={
                "parent_agent_ids": [p1.agent_id, p2.agent_id],
                "child_agent_id": 999,
            },
        )
        chosen = _linked_memory_policy_donor(child, p1, p2)
        if int(child.memory_dim) != int(chosen.genome.memory_dim) and (
            (int(chosen.genome.memory_dim) == 0 and int(child.memory_dim) > 0)
            or (int(chosen.genome.memory_dim) > 0 and int(child.memory_dim) == 0)
        ):
            flip_seed = s
            cloned_policy = _clone_linked_policy_controller(chosen.policy)
            error_type = None
            error_msg = None
            try:
                _validate_linked_memory_controller(child, chosen, cloned_policy)
            except Exception as exc:
                error_type = type(exc).__name__
                error_msg = str(exc)
            return {
                "case": label,
                "seed": flip_seed,
                "donor_agent_id": chosen.agent_id,
                "donor_policy_type": type(chosen.policy).__name__,
                "donor_memory_dim": int(chosen.genome.memory_dim),
                "donor_use_gru": bool(chosen.genome.use_gru),
                "child_memory_dim": int(child.memory_dim),
                "child_use_gru": bool(child.use_gru),
                "error_type": error_type,
                "error_message": error_msg,
            }
    raise RuntimeError(f"no crossing seed found for {label}")


def main() -> None:
    p_mlp_1 = make_parent(1, memory_dim=0, use_gru=False)
    p_mlp_2 = make_parent(2, memory_dim=0, use_gru=False)
    p_gru_1 = make_parent(3, memory_dim=8, use_gru=True)
    p_gru_2 = make_parent(4, memory_dim=8, use_gru=True)

    res = {
        "mlp_to_gru_0_to_8": run_case("mlp_0_to_8", p_mlp_1, p_mlp_2, 0),
        "gru_to_mlp_8_to_0": run_case("gru_8_to_0", p_gru_1, p_gru_2, 0),
        "step_prob_at_mut_rate_0_20": float(0.25 * 0.20),
    }
    # Verify single-step mutation probability directly.
    flips = sum(
        1 for s in range(10000) if _mutate_memory_dim_step(0, random.Random(s), 0.20) != 0
    )
    res["empirical_0_to_8_rate_10k"] = flips / 10000.0
    out_path = Path(__file__).resolve().parent / "repro_diploid_memory_dim_crash.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
