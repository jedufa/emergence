from __future__ import annotations

"""
simulation/runner_pkg/runner_ticks_common.py

Shared helpers/constants for the per-generation tick loop modules.

Why this exists:
- Keeps small, stable utilities and constants in one place
- Avoids circular imports between the tick mixins

Notes:
- "tick" is the simulation's smallest time-advance unit (formerly called "step").
- We keep the logic identical to the old implementation; this refactor is structural.
"""

import numpy as np

from env.gridworld_pkg.constants import ACT_ATTACK, ACT_REST, ACT_GATHER

# Drives live on Agent.drives: [hunger, pain, fatigue, fear]
DRIVE_HUNGER = 0
DRIVE_PAIN = 1
DRIVE_FATIGUE = 2
DRIVE_FEAR = 3
N_DRIVES = 4


def clamp01(x: float) -> float:
    """
    Clamp a number into [0, 1].

    Args:
        x: Input value.

    Returns:
        The clamped value.
    """
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def world_position(env, agent_id: int) -> tuple[int, int] | None:
    """Return coordinates by biological ID, including IDs above slot capacity."""
    aid = int(agent_id)
    if hasattr(env, "_resolve_world_slot"):
        if aid not in env._agent_id_to_world_slot:
            return None
        slot, _ = env._resolve_world_slot(aid)
        if env.agent_world_alive_by_slot[slot]:
            return int(env.agent_pos_y_by_slot[slot]), int(env.agent_pos_x_by_slot[slot])
    elif 0 <= aid < len(env.agent_pos_y) and (
        not hasattr(env, "agent_alive") or env.agent_alive[aid]
    ):
        # Legacy array-only adapters use biological IDs directly.
        return int(env.agent_pos_y[aid]), int(env.agent_pos_x[aid])
    return None


def birth_parent_snapshot(*parents):
    """Capture only the parent fields changed by a pending birth."""
    return [
        (parent, parent.energy, parent.repro_cooldown,
         parent.stats.offspring_count, parent.stats.first_repro_step)
        for parent in parents
    ]


def refund_birth_parents(parent_before, *, state=None) -> None:
    for parent, energy, cooldown, offspring_count, first_repro_step in parent_before:
        parent.energy = energy
        parent.repro_cooldown = cooldown
        parent.stats.offspring_count = offspring_count
        parent.stats.first_repro_step = first_repro_step
        if state is not None:
            slot = state.slot_for_agent_id(int(parent.agent_id))
            if slot < 0:
                raise RuntimeError("birth refund lost resident parent slot")
            state.energy[slot] = energy
            state.repro_cooldown[slot] = cooldown
            state.offspring_count[slot] = offspring_count
            state.first_repro_step[slot] = first_repro_step


def birth_position(env, agent_id, reserved_tiles):
    if hasattr(env, "_resolve_world_slot"):
        return env.find_adjacent_empty(agent_id, excluded=reserved_tiles)
    # Legacy adapters implement only the one-argument method.
    pos = env.find_adjacent_empty(agent_id)
    return None if pos in reserved_tiles else pos


def discard_unplaced_child(population, child):
    if hasattr(population, "discard_unplaced_child"):
        population.discard_unplaced_child(child)
        return
    if hasattr(population, "_slots"):
        raise RuntimeError("slot-owning population cannot discard unplaced child")
    # Legacy dictionary-only population adapters have no slot allocator.
    child.alive = False
    population.agents.pop(int(child.agent_id), None)


def rest_recovery_amounts(cfg, streak, multiplier):
    """Return the acute and chronic reductions at this rest streak."""
    if streak <= 0 or not getattr(cfg, "enable_injury", False):
        return 0.0, 0.0
    scale = max(0.0, float(multiplier))
    injury = scar = 0.0
    if streak >= int(getattr(cfg, "injury_recover_requires_streak", 0)):
        rate = float(getattr(cfg, "injury_recover_per_rest_step", getattr(cfg, "injury_recover_per_rest", 0.0)))
        injury = max(0.0, rate) * scale
    if getattr(cfg, "enable_scar", False) and streak >= int(getattr(cfg, "scar_recover_requires_streak", 0)):
        scar = max(0.0, float(getattr(cfg, "scar_recover_per_rest_step", 0.0))) * scale
    return injury, scar


def maintenance_payment(energy: float, base: float, opportunity_cost: float) -> tuple[float, float]:
    """Pay the base fee first. Return the actual debit and its opportunity component."""
    available = max(0.0, float(energy))
    total = min(available, base + opportunity_cost)
    return total, min(opportunity_cost, max(0.0, available - base))


def world_live_ids(env) -> np.ndarray:
    """Canonical biological order without a max-ID-sized allocation."""
    if hasattr(env, "agent_world_alive_by_slot"):
        ids = env.slot_to_agent_id[env.agent_world_alive_by_slot]
        return np.sort(ids, kind="stable")
    return np.flatnonzero(env.agent_alive)


def world_present(env, aid: int) -> bool:
    # Preserve the fast low-ID compatibility path for the hot policy loop.
    if 0 <= aid < len(env.agent_alive):
        return bool(env.agent_alive[aid])
    return world_position(env, aid) is not None
