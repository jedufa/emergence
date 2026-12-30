#!/usr/bin/env python3
"""CPU reproduction suite for A01 findings on GridWorld and Runner mixins.

Historical fixture. Use replay.py with the pinned public snapshot.
Exercises real production code paths directly with minimal synthetic fixtures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "engine"))

import numpy as np

from env.gridworld_pkg.constants import ACT_ATTACK, ACT_REST, EMPTY
from env.gridworld_pkg.stepping import SteppingMixin
from simulation.runner_pkg.runner_ticks_combat import TickCombatMixin
from simulation.runner_pkg.runner_ticks_recovery import TickRecoveryMixin
from simulation.runner_pkg.runner_ticks_reproduction import TickReproductionMixin


class MinimalGridWorld(SteppingMixin):
    def __init__(self, *, width: int = 8, height: int = 8, cap: int = 16, **cfg_overrides):
        cfg = types.SimpleNamespace(
            width=width,
            height=height,
            move_cost=1.0,
            gather_cost=0.5,
            rest_cost=0.1,
            attack_cost=1.0,
            food_energy=5.0,
            enable_biomes=False,
            biome_wild_action_cost_mult=1.0,
            biome_wild_hazard_prob=0.0,
            biome_wild_hazard_damage=0.0,
            biome_wild_hazard_injury_per_damage=0.0,
            enable_injury=False,
            injury_action_cost_penalty=0.0,
            injury_max=10.0,
            injury_per_damage=0.0,
            enable_scar=False,
            scar_max=10.0,
            scar_cost_weight=1.0,
            injury_penalty_curve_power=1.0,
            scar_start_threshold=0.0,
            scar_gain_per_injury=0.0,
            scar_gain_base=0.0,
            enable_combat=True,
            attack_damage=10.0,
            migration_pressure_enable=False,
            max_energy=100.0,
            patch_world_enable=False,
            patch_movement_cost_apply_enable=False,
        )
        for k, v in cfg_overrides.items():
            setattr(cfg, k, v)
        self.cfg = cfg
        self.rng = np.random.default_rng(0)
        self.action_cost_mult = 1.0
        self.rest_cost_mult = 1.0
        self.grid = np.full((height, width), EMPTY, dtype=np.int8)
        self.agent_grid = np.full((height, width), -1, dtype=np.int32)
        self.biome_grid = np.zeros((height, width), dtype=np.int8)
        self.hazard_rate_map = np.ones((height, width), dtype=np.float32)
        self.patch_world_enable = bool(cfg.patch_world_enable)
        self.patch_movement_cost = np.ones((height, width), dtype=np.float32)
        self.patch_food_amount = np.zeros((height, width), dtype=np.float32)
        self.patch_scent_emit_pending = np.zeros((height, width), dtype=np.float32)
        self.patch_waste_emit_pending = np.zeros((height, width), dtype=np.float32)
        self.agent_alive = np.zeros((cap,), dtype=bool)
        self.agent_pos_y = np.full((cap,), -1, dtype=np.int32)
        self.agent_pos_x = np.full((cap,), -1, dtype=np.int32)
        self.agent_pos_y_by_slot = np.full((cap,), -1, dtype=np.int32)
        self.agent_pos_x_by_slot = np.full((cap,), -1, dtype=np.int32)
        self.slot_to_agent_id = np.full((cap,), -1, dtype=np.int32)
        self._id_to_slot: dict[int, int] = {}
        self.action_consequence_telemetry_enable = True

    def place(self, slot: int, agent_id: int, y: int, x: int) -> None:
        self.agent_alive[agent_id] = True
        self.agent_pos_y[agent_id] = y
        self.agent_pos_x[agent_id] = x
        self.agent_pos_y_by_slot[slot] = y
        self.agent_pos_x_by_slot[slot] = x
        self.slot_to_agent_id[slot] = agent_id
        self.agent_grid[y, x] = slot
        self._id_to_slot[agent_id] = slot

    def _resolve_world_slot(self, agent_id: int, require_alive: bool = True):
        slot = self._id_to_slot[agent_id]
        return (slot, False)

    def _effective_max_energy_vec(self, injuries, scars):
        return np.full_like(injuries, float(self.cfg.max_energy), dtype=np.float32)


def test_gridworld_combat_dead_attacker_and_id_order() -> dict[str, object]:
    # Case A: Agent 1 (low ID) attacks East -> kills Agent 2 (health=5, dmg=10).
    # Agent 2 is ALSO ordered to attack East -> hits Agent 3!
    # Under simultaneous semantics, Agent 2's death shouldn't happen before choosing targets OR Agent 2 shouldn't attack after dying.
    # Here, Agent 1 kills Agent 2 BEFORE Agent 2's loop iteration, and Agent 2 STILL attacks Agent 3!
    env = MinimalGridWorld(attack_damage=10.0)
    env.place(0, 1, 2, 2)  # attacker 1 at (2,2), attacks east -> (2,3)
    env.place(1, 2, 2, 3)  # agent 2 at (2,3), health=5 (killed by agent 1), attacks east -> (2,4)
    env.place(2, 3, 2, 4)  # agent 3 at (2,4), health=20
    ids = np.array([1, 2, 3], dtype=np.int32)
    actions = np.array([ACT_ATTACK, ACT_ATTACK, ACT_REST], dtype=np.int32)
    energies = np.array([50.0, 50.0, 50.0], dtype=np.float32)
    healths = np.array([20.0, 5.0, 20.0], dtype=np.float32)
    injuries = np.zeros((3,), dtype=np.float32)
    died, ne, nh, fg, ni, ns = env.step_agents_batch(ids, actions, energies, healths, injuries)

    # Case B: Wild biome hazard kills Agent 1 (health=5, dmg=10) BEFORE _combat_kernel,
    # yet _combat_kernel only checks new_energy <= 0, so dead Agent 1 still hits Agent 2!
    env_h = MinimalGridWorld(
        enable_biomes=True,
        biome_wild_hazard_prob=1.0,
        biome_wild_hazard_damage=10.0,
        attack_damage=10.0,
    )
    env_h.biome_grid[2, 2] = 1  # BIOME_WILD -> kills agent 1 before combat
    env_h.place(0, 1, 2, 2)
    env_h.place(1, 2, 2, 3)
    died_h, _, nh_h, _, _, _ = env_h.step_agents_batch(
        np.array([1, 2], dtype=np.int32),
        np.array([ACT_ATTACK, ACT_REST], dtype=np.int32),
        np.array([50.0, 50.0], dtype=np.float32),
        np.array([5.0, 20.0], dtype=np.float32),
        np.zeros((2,), dtype=np.float32),
    )

    # Case C: Target-selection depends purely on biological ID ordering!
    # Agent X at (2,2) health=10; Agent Y at (2,3) health=12; Agent Z at (2,4) health=10.
    # Agent A at (1,3) attacks weakest neighbor of (2,3)=(2,3) or if A is at (2,2) etc.
    # Cleaner setup:
    #   Target T1 at (2,2) with health=10
    #   Target T2 at (2,4) with health=10
    #   Wait: make Attacker A1 at (2,1) (adj only to T1=(2,2)),
    #         Attacker A2 at (2,3) (adj to T1=(2,2) and T2=(2,4)),
    #   Actually make T1 health=10, T2 health=8, both adjacent to A2 at (2,3), and A1 at (2,1) deals 5 dmg to T1.
    #   - If A1 has LOWER ID than A2: A1 drops T1 from 10->5, then A2 sees T1=5 < T2=8 and attacks T1 (T1 ends at 0, T2 at 8)!
    #   - If A1 has HIGHER ID than A2: A2 sees T1=10 > T2=8 and attacks T2 (T2 ends at 3), then A1 drops T1 from 10->5 (T1 ends at 5, T2 at 3)!
    def run_id_order(a1_id: int, a2_id: int, t1_id: int, t2_id: int):
        e = MinimalGridWorld(attack_damage=5.0, cap=32)
        e.place(0, a1_id, 2, 1)  # adj only to T1 (2,2)
        e.place(1, t1_id, 2, 2)  # health=10
        e.place(2, a2_id, 2, 3)  # adj to T1 (2,2) and T2 (2,4)
        e.place(3, t2_id, 2, 4)  # health=8
        _, _, nh_out, _, _, _ = e.step_agents_batch(
            np.array([a1_id, t1_id, a2_id, t2_id], dtype=np.int32),
            np.array([ACT_ATTACK, ACT_REST, ACT_ATTACK, ACT_REST], dtype=np.int32),
            np.array([50.0, 50.0, 50.0, 50.0], dtype=np.float32),
            np.array([20.0, 10.0, 20.0, 8.0], dtype=np.float32),
            np.zeros((4,), dtype=np.float32),
        )
        return {"t1_health": float(nh_out[1]), "t2_health": float(nh_out[3])}

    return {
        "case_a_killed_by_attacker_still_attacks": {
            "agent1_health_before_after": [20.0, float(nh[0])],
            "agent2_died": bool(died[1]),
            "agent2_health_after": float(nh[1]),
            "agent3_health_before_after": [20.0, float(nh[2])],
        },
        "case_b_killed_by_wild_hazard_still_attacks": {
            "agent1_died": bool(died_h[0]),
            "agent1_health_after": float(nh_h[0]),
            "agent2_health_before_after": [20.0, float(nh_h[1])],
        },
        "case_c_target_selection_depends_on_id_order": {
            "a1_id_1_a2_id_2": run_id_order(1, 2, 10, 11),
            "a1_id_20_a2_id_2": run_id_order(20, 2, 10, 11),
        },
    }


def test_gridworld_movement_sequential_id_bias() -> dict[str, object]:
    # Trailing / blocking asymmetry:
    # A at (2,2) moves East (action=2) to (2,3).
    # B at (2,3) moves East (action=2) to (2,4) (empty).
    def run_follow(a_id: int, b_id: int):
        e = MinimalGridWorld(cap=32)
        e.place(0, a_id, 2, 2)
        e.place(1, b_id, 2, 3)
        e.step_agents_batch(
            np.array([a_id, b_id], dtype=np.int32),
            np.array([2, 2], dtype=np.int32),  # both move East
            np.array([50.0, 50.0], dtype=np.float32),
            np.array([20.0, 20.0], dtype=np.float32),
            np.zeros((2,), dtype=np.float32),
        )
        return {
            "a_x_after": int(e.agent_pos_x[a_id]),
            "b_x_after": int(e.agent_pos_x[b_id]),
        }

    # Contested empty cell (2,3): A at (2,2) moves East (2), B at (2,4) moves West (3)
    def run_contest(a_id: int, b_id: int):
        e = MinimalGridWorld(cap=32)
        e.place(0, a_id, 2, 2)
        e.place(1, b_id, 2, 4)
        e.step_agents_batch(
            np.array([a_id, b_id], dtype=np.int32),
            np.array([2, 3], dtype=np.int32),
            np.array([50.0, 50.0], dtype=np.float32),
            np.array([20.0, 20.0], dtype=np.float32),
            np.zeros((2,), dtype=np.float32),
        )
        return {
            "a_x_after": int(e.agent_pos_x[a_id]),
            "b_x_after": int(e.agent_pos_x[b_id]),
        }

    # Origin biome cost vs destination patch movement cost
    e_cost = MinimalGridWorld(
        enable_biomes=True,
        biome_wild_action_cost_mult=3.0,
        patch_world_enable=True,
        patch_movement_cost_apply_enable=True,
        move_cost=1.0,
    )
    e_cost.biome_grid[2, 2] = 1  # origin WILD (3x)
    e_cost.biome_grid[2, 3] = 0  # destination SAFE (1x)
    e_cost.patch_movement_cost[2, 2] = 1.0
    e_cost.patch_movement_cost[2, 3] = 2.0
    e_cost.place(0, 1, 2, 2)
    _, ne_cost, _, _, _, _ = e_cost.step_agents_batch(
        np.array([1], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.array([50.0], dtype=np.float32),
        np.array([20.0], dtype=np.float32),
        np.zeros((1,), dtype=np.float32),
    )

    return {
        "follow_asymmetry": {
            "a_id_1_b_id_2_blocked": run_follow(1, 2),
            "a_id_2_b_id_1_follows": run_follow(2, 1),
        },
        "contest_winner_by_id": {
            "a_id_1_b_id_2": run_contest(1, 2),
            "a_id_2_b_id_1": run_contest(2, 1),
        },
        "origin_biome_times_dest_patch_cost": {
            "energy_before": 50.0,
            "energy_after": float(ne_cost[0]),
            "total_cost_charged": float(50.0 - ne_cost[0]),
        },
    }


def test_runner_recovery_double_count_and_combat_dropped_attack() -> dict[str, object]:
    # Test TickRecoveryMixin._idle_charge_total_gen quadratic accumulation
    class DummyRecovery(TickRecoveryMixin):
        def __init__(self):
            self.env_cfg = types.SimpleNamespace(enable_rest_charge=True, enable_injury=False)
            self.sim_cfg = types.SimpleNamespace(
                rest_streak_free=0,
                rest_charge_energy=1.0,
                rest_charge_growth=0.0,
                rest_deficit_to_health=1.0,
                cxxrewrite_resident_scalar_sync_enable=False,
            )
            self.env = types.SimpleNamespace(remove_agent=lambda aid: None)

    agent = types.SimpleNamespace(
        agent_id=1,
        alive=True,
        energy=100.0,
        health=100.0,
        rest_streak=0,
        stats=types.SimpleNamespace(idle_charge_paid=0.0),
    )
    r = DummyRecovery()
    streaks: dict[int, int] = {}
    per_tick_total = []
    for _ in range(4):
        r._apply_rest_and_recovery([agent], np.array([ACT_REST]), streaks, 1.0, 0, {})
        per_tick_total.append(r._idle_charge_total_gen)

    # Test TickCombatMixin drops attack count for agent killed earlier in tick
    class DummyCombat(TickCombatMixin):
        def __init__(self):
            self.env_cfg = types.SimpleNamespace(enable_combat=True)

    c = DummyCombat()
    dead_attacker = types.SimpleNamespace(
        agent_id=1,
        alive=False,  # killed in _apply_env_tick / WDL / rest after _combat_kernel executed its attack!
        stats=types.SimpleNamespace(attacks=0),
    )
    c._handle_attacks([dead_attacker], np.array([ACT_ATTACK]), 1, 0.0)

    return {
        "recovery_actual_agent_idle_charge_paid_4_ticks": float(agent.stats.idle_charge_paid),
        "recovery_reported_idle_charge_total_gen_by_tick": per_tick_total,
        "combat_dead_attacker_recorded_attacks": int(dead_attacker.stats.attacks),
    }


def test_runner_reproduction_stale_lro4_and_unrefunded_add_agent() -> dict[str, object]:
    class DummyEnv:
        def __init__(self):
            self.agent_alive = np.zeros((16,), dtype=bool)
            self.agent_pos_y = np.full((16,), -1, dtype=np.int32)
            self.agent_pos_x = np.full((16,), -1, dtype=np.int32)
            self.agent_grid = np.full((8, 8), -1, dtype=np.int32)
            self.rng = np.random.default_rng(7)
            self.patch_world_enable = False
            self.add_calls = 0

        def find_adjacent_empty(self, aid: int):
            y, x = int(self.agent_pos_y[aid]), int(self.agent_pos_x[aid])
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < 8 and 0 <= nx < 8 and self.agent_grid[ny, nx] == -1:
                    return (ny, nx)
            return None

        def add_agent(self, aid: int, pos):
            self.add_calls += 1
            if self.add_calls == 2:
                raise ValueError("simulated full grid/capacity error on second birth")
            self.agent_alive[aid] = True
            self.agent_pos_y[aid] = pos[0]
            self.agent_pos_x[aid] = pos[1]
            self.agent_grid[pos[0], pos[1]] = aid

    def make_agent(aid: int, energy: float):
        return types.SimpleNamespace(
            agent_id=aid,
            alive=True,
            energy=energy,
            injury=0.0,
            scar=0.0,
            repro_cooldown=0,
            rest_streak=0,
            genome=types.SimpleNamespace(reproduction_threshold=50.0),
            stats=types.SimpleNamespace(
                offspring_count=0,
                first_repro_step=None,
                survival_steps=5,
                parent_ids=(),
            ),
        )

    recorded_births = []

    class DummyBO:
        def record_successful_birth(self, **kwargs):
            recorded_births.append(
                {
                    "child_id": kwargs["child"].agent_id,
                    "primary_parent_id": kwargs["primary_parent"].agent_id,
                    "placement_fields": dict(kwargs["placement_fields"]),
                }
            )

    class DummyPop:
        def __init__(self, agents):
            self.agents = {a.agent_id: a for a in agents}
            self.next_id = 10

        def make_child(self, p1, p2, energy, buckets=None):
            cid = self.next_id
            self.next_id += 1
            c = make_agent(cid, energy)
            c.stats.parent_ids = (p1.agent_id, p2.agent_id)
            self.agents[cid] = c
            return c

    class DummyRunner(TickReproductionMixin):
        def __init__(self):
            self.env_cfg = types.SimpleNamespace(
                enable_injury=False,
                enable_scar=False,
                reproduce_requires_mate=False,
                reproduce_parent_energy_share=0.5,
                reproduce_min_energy_buffer=10.0,
                reproduce_cooldown_steps=3,
                reproduce_try_prob=1.0,
                height=8,
                width=8,
            )
            self.sim_cfg = types.SimpleNamespace(
                chemistry_functional_coupling_enable=False,
                chemistry_repro_viability_enable=False,
                lineage_reproduction_funnel_reporting_enable=False,
                lro1_reproductive_opportunity_enable=False,
                lro4_offspring_dispersal_enable=False,
            )
            self.env = DummyEnv()
            p1 = make_agent(1, 100.0)
            p2 = make_agent(2, 100.0)
            p3 = make_agent(3, 100.0)
            self.agents = [p1, p2, p3]
            for a, (y, x) in zip(self.agents, ((1, 1), (5, 5), (7, 7))):
                self.env.agent_alive[a.agent_id] = True
                self.env.agent_pos_y[a.agent_id] = y
                self.env.agent_pos_x[a.agent_id] = x
                self.env.agent_grid[y, x] = a.agent_id
            # Surround p3 at (7,7) with occupied sentinel cells so p3 gets spawn_pos=None and base_candidate_count=0!
            self.env.agent_grid[6, 7] = 99
            self.env.agent_grid[7, 6] = 99
            self.pop = DummyPop(self.agents)
            self.np_rng = np.random.default_rng(1)
            self.branch_observability = DummyBO()
            self.behavior_logger = types.SimpleNamespace(register_agent=lambda *a, **kw: None)
            self._tick = 5
            self.gen = 0
            self._birth_attempts_gen = 0
            self._birth_fail_no_space_gen = 0

        def _sync_bank_for_agents(self, *a, **kw):
            pass

    runner = DummyRunner()
    succ, fail = runner._handle_births(runner.agents, 0, 0, {})
    return {
        "successful_births": succ,
        "failed_births": fail,
        "parent1_pos": [1, 1],
        "parent2_pos": [5, 5],
        "parent2_energy_after_failed_add_agent_was_100": runner.agents[1].energy,
        "parent2_cooldown_after_failed_add_agent": runner.agents[1].repro_cooldown,
        "parent2_offspring_count_after_failed_add_agent": runner.agents[1].stats.offspring_count,
        "recorded_birth_in_bo_has_parent3_stale_placement_fields": recorded_births,
    }


def main() -> None:
    out = {
        "gridworld_combat": test_gridworld_combat_dead_attacker_and_id_order(),
        "gridworld_movement": test_gridworld_movement_sequential_id_bias(),
        "runner_recovery_and_combat": test_runner_recovery_double_count_and_combat_dropped_attack(),
        "runner_reproduction": test_runner_reproduction_stale_lro4_and_unrefunded_add_agent(),
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
