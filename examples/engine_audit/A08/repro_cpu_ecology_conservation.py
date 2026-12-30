"""Minimal CPU reproductions for A08 (Ecology, Physics, and Conservation).

Historical fixture. Use replay.py with the pinned public snapshot.
Does not modify any repository files.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
ENGINE_ROOT = REPO_ROOT / "engine"
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from env.env_config import EnvConfig
from env.gridworld import GridWorld
from env.gridworld_pkg.constants import (
    ACT_ATTACK,
    ACT_GATHER,
    ACT_MOVE_E,
    ACT_MOVE_N,
    ACT_REST,
    EMPTY,
    FOOD,
)
from env.gridworld_pkg.patch_world import (
    RESPEC0B_RESOURCE_A,
    RESPEC0B_RESOURCE_B,
    apply_respec0b_resource_gather,
    eed_fixed_resource_axis,
    settle_eed_resource_impact,
)
from env.gridworld_pkg.spatial_droughts import SpatialDroughtSystem
from env.gridworld_pkg.state import BIOME_SAFE, BIOME_WILD
from simulation.runner_pkg.runner_config import SimConfig
from simulation.runner_pkg.runner_rest import RestMixin
from simulation.runner_pkg.runner_shock import ShockMixin
from simulation.runner_pkg.runner_ticks_env_apply import TickEnvApplyMixin
from simulation.runner_pkg.runner_ticks_maintenance import TickMaintenanceMixin
from simulation.runner_pkg.runner_ticks_recovery import TickRecoveryMixin
from simulation.runner_pkg.runner_ticks_reproduction import TickReproductionMixin
from simulation.runnercore import tick_loop as rc_tick_loop


def make_env(cfg: EnvConfig, seed: int = 123) -> GridWorld:
    rng = np.random.default_rng(seed)
    return GridWorld(cfg=cfg, seed=seed, run_dir=None, rng=rng)


def test_tier3_negative_move_cost_free_energy() -> dict:
    """stepping.py:868-875 allows negative total move costs -> free energy."""
    cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=False,
        enable_injury=False,
        enable_scar=False,
        enable_combat=False,
        move_cost=0.20,
        migration_pressure_enable=True,
        tier3_regions_spec={"mode": "grid", "grid": {"region_rows": 1, "region_cols": 2}},
        tier3_movement_cost_map={
            "enable": True,
            "base_move_cost": 1.0,
            "cost_by_region": [1.0, 0.0],
            "apply_on": "successful_move",
            "lookup": "destination_region",
        },
    )
    env = make_env(cfg)
    env.add_agent(0, pos=(1, 1))  # region 0; east neighbor (1, 2) is region 1
    e0 = np.array([50.0], dtype=np.float32)
    h0 = np.array([10.0], dtype=np.float32)
    inj0 = np.array([0.0], dtype=np.float32)
    died, e1, h1, fg, _, _ = env.step_agents_batch(
        np.array([0], dtype=np.int32),
        np.array([ACT_MOVE_E], dtype=np.int32),
        e0,
        h0,
        inj0,
    )
    return {
        "energy_before": float(e0[0]),
        "energy_after": float(e1[0]),
        "energy_delta": float(e1[0] - e0[0]),
        "food_gained": float(fg[0]),
        "tier3_extra_move_cost_sum": float(env.tier3_last_step_stats["extra_move_cost_sum"]),
        "new_pos": [int(env.agent_pos_y[0]), int(env.agent_pos_x[0])],
        "died": bool(died[0]),
    }


def test_origin_vs_dest_move_cost_asymmetry() -> dict:
    """stepping.py charges biome cost at origin, patch/tier3 cost at destination."""
    cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=True,
        biome_wild_action_cost_mult=2.0,
        biome_wild_hazard_prob=0.0,
        enable_injury=False,
        enable_scar=False,
        enable_combat=False,
        move_cost=1.0,
        patch_world_enable=True,
        patch_movement_cost_apply_enable=True,
        patch_movement_cost_energy_scale=1.0,
        migration_pressure_enable=True,
        tier3_regions_spec={"mode": "grid", "grid": {"region_rows": 1, "region_cols": 2}},
        tier3_movement_cost_map={
            "enable": True,
            "base_move_cost": 1.0,
            "cost_by_region": [1.0, 2.0],
            "apply_on": "successful_move",
            "lookup": "destination_region",
        },
    )
    env = make_env(cfg)
    env.biome_grid[:, :] = BIOME_SAFE
    env.biome_grid[1, 1] = BIOME_WILD  # origin is WILD, dest (1, 2) is SAFE
    env.patch_movement_cost[:, :] = 1.0
    env.patch_movement_cost[1, 2] = 3.0  # dest terrain cost = 3.0
    env.add_agent(0, pos=(1, 1))
    _, e_wild_to_safe, _, _, _, _ = env.step_agents_batch(
        np.array([0], dtype=np.int32),
        np.array([ACT_MOVE_E], dtype=np.int32),
        np.array([50.0], dtype=np.float32),
        np.array([10.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
    )

    env2 = make_env(cfg)
    env2.biome_grid[:, :] = BIOME_SAFE
    env2.biome_grid[1, 2] = BIOME_WILD  # origin is SAFE, dest (1, 2) is WILD
    env2.patch_movement_cost[:, :] = 1.0
    env2.patch_movement_cost[1, 2] = 3.0
    env2.add_agent(0, pos=(1, 1))
    _, e_safe_to_wild, _, _, _, _ = env2.step_agents_batch(
        np.array([0], dtype=np.int32),
        np.array([ACT_MOVE_E], dtype=np.int32),
        np.array([50.0], dtype=np.float32),
        np.array([10.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
    )
    # Also verify origin=SAFE, dest=WILD with biome_wild=2.0 -> cost = 1.0 * (1 + 1*(3-1)) + 1.0*(2-1) = 4.0
    # Whereas origin=WILD, dest=SAFE -> cost = (1.0 * 2.0) * (1 + 1*(3-1)) + 1.0*(2-1) = 7.0
    return {
        "wild_origin_to_safe_dest_cost": float(50.0 - e_wild_to_safe[0]),
        "safe_origin_to_wild_dest_cost": float(50.0 - e_safe_to_wild[0]),
        "expected_if_origin_biome_and_dest_patch_tier3": [7.0, 4.0],
    }


def test_dead_attacker_still_attacks() -> dict:
    """stepping.py _combat_kernel checks new_energy > 0, not new_health > 0."""
    cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=True,
        biome_wild_hazard_prob=1.0,
        biome_wild_hazard_damage=5.0,
        enable_injury=False,
        enable_scar=False,
        enable_combat=True,
        attack_damage=2.0,
        attack_cost=0.5,
        move_cost=0.1,
    )
    env = make_env(cfg)
    env.biome_grid[:, :] = BIOME_SAFE
    env.biome_grid[1, 1] = BIOME_WILD  # agent 0 dies from hazard (health 1 - 5 = -4)
    env.add_agent(0, pos=(1, 1))
    env.add_agent(1, pos=(1, 2))
    died, e1, h1, _, _, _ = env.step_agents_batch(
        np.array([0, 1], dtype=np.int32),
        np.array([ACT_ATTACK, ACT_REST], dtype=np.int32),
        np.array([10.0, 10.0], dtype=np.float32),
        np.array([1.0, 10.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
    )
    return {
        "attacker_health_after_hazard": float(h1[0]),
        "attacker_energy_after_cost": float(e1[0]),
        "attacker_died": bool(died[0]),
        "target_health_after": float(h1[1]),
        "target_damage_taken_from_dead_attacker": float(10.0 - h1[1]),
    }


def test_rest_charge_dead_and_divergences() -> dict:
    """runner_ticks_recovery.py reads env_cfg.enable_rest_charge (missing on EnvConfig)."""
    env_cfg = EnvConfig(width=4, height=4, enable_injury=True, enable_scar=True)
    sim_cfg = SimConfig()
    env = make_env(env_cfg)
    env.add_agent(0, pos=(1, 1))

    class _DummyRunner(TickRecoveryMixin, RestMixin):
        pass

    def _make_agent(aid: int = 0, energy: float = 5.0, health: float = 10.0, injury: float = 2.0, scar: float = 1.0):
        return types.SimpleNamespace(
            agent_id=aid,
            alive=True,
            energy=energy,
            health=health,
            injury=injury,
            scar=scar,
            rest_streak=0,
            stats=types.SimpleNamespace(idle_charge_paid=0.0),
        )

    # Case 1: Default configs (sim_cfg.enable_rest_charge=True, env_cfg lacks it)
    r_default = _DummyRunner()
    r_default.env_cfg = env_cfg
    r_default.sim_cfg = sim_cfg
    r_default.env = env
    a_def = _make_agent()
    streaks = {}
    for _ in range(12):
        r_default._apply_rest_and_recovery([a_def], np.array([ACT_REST], dtype=np.int32), streaks, 1.0, 0)

    # Case 2: Force env_cfg.enable_rest_charge=True to expose secondary defects
    env_cfg_forced = EnvConfig(
        width=4,
        height=4,
        enable_injury=True,
        enable_scar=True,
        injury_recover_requires_streak=6,
        injury_recover_per_rest_step=0.1,
        scar_recover_requires_streak=6,
        scar_recover_per_rest_step=0.05,
    )
    setattr(env_cfg_forced, "enable_rest_charge", True)
    sim_cfg_forced = SimConfig(
        enable_rest_charge=True,
        rest_streak_free=2,
        rest_charge_energy=1.0,
        rest_charge_growth=0.5,
        rest_deficit_to_health=2.0,
    )
    env2 = make_env(env_cfg_forced)
    env2.add_agent(0, pos=(1, 1))
    r_forced = _DummyRunner()
    r_forced.env_cfg = env_cfg_forced
    r_forced.sim_cfg = sim_cfg_forced
    r_forced.env = env2
    a_forced = _make_agent(energy=100.0, health=10.0, injury=2.0, scar=1.0)
    streaks2 = {}
    # Step 1..5 (below injury_recover_requires_streak=6)
    for _ in range(5):
        r_forced._apply_rest_and_recovery([a_forced], np.array([ACT_REST], dtype=np.int32), streaks2, 1.0, 0)
    inj_at_streak_5 = float(a_forced.injury)
    paid_after_5 = float(a_forced.stats.idle_charge_paid)
    gen_total_after_5 = float(r_forced._idle_charge_total_gen)
    # Run death case
    env3 = make_env(env_cfg_forced)
    env3.add_agent(0, pos=(1, 1))
    r_death = _DummyRunner()
    r_death.env_cfg = env_cfg_forced
    r_death.sim_cfg = sim_cfg_forced
    r_death.env = env3
    a_dead = _make_agent(energy=0.5, health=1.0, injury=0.0, scar=0.0)
    streaks3 = {}
    deaths = 0
    for _ in range(4):
        deaths = r_death._apply_rest_and_recovery([a_dead], np.array([ACT_REST], dtype=np.int32), streaks3, 1.0, deaths)
    # Compare runner_rest.py charge formula at streak=3 (over=1)
    a_ref = _make_agent(energy=100.0)
    ref_charge, _ = r_forced._apply_rest_charge(a_ref, rest_streak=3)
    # runner_ticks_recovery at streak=3 (over=1)
    env4 = make_env(env_cfg_forced)
    env4.add_agent(0, pos=(1, 1))
    r_cmp = _DummyRunner()
    r_cmp.env_cfg = env_cfg_forced
    r_cmp.sim_cfg = sim_cfg_forced
    r_cmp.env = env4
    a_rec = _make_agent(energy=100.0)
    r_cmp._apply_rest_and_recovery([a_rec], np.array([ACT_REST], dtype=np.int32), {0: 2}, 1.0, 0)

    return {
        "has_attr_env_cfg_enable_rest_charge": hasattr(env_cfg, "enable_rest_charge"),
        "sim_cfg_enable_rest_charge_default": bool(sim_cfg.enable_rest_charge),
        "default_after_12_rests_energy": float(a_def.energy),
        "default_after_12_rests_injury": float(a_def.injury),
        "default_after_12_rests_streak": int(a_def.rest_streak),
        "forced_injury_at_streak_5_req_6": inj_at_streak_5,
        "forced_scar_after_5_and_6": float(a_forced.scar),
        "forced_actual_agent_paid_after_5": paid_after_5,
        "forced_reported_idle_charge_total_gen_after_5": gen_total_after_5,
        "forced_death_count": int(deaths),
        "forced_reported_idle_charge_deaths_gen": int(r_death._idle_charge_deaths_gen),
        "charge_formula_runner_rest_over1": float(ref_charge),
        "charge_formula_runner_ticks_recovery_over1": float(a_rec.stats.idle_charge_paid),
    }


def test_drought_ignored_in_biomes_and_explicit_gt1_bypass() -> dict:
    """food.py ignores drought_spawn_mult_map when enable_biomes=True;
    spatial_droughts.py explicit overrides bypass allow_gt1=False."""
    spec = {
        "composition": {"stack_rule": "multiply", "allow_gt1": False},
        "regions": [
            {
                "id": "left",
                "bounds": {"x0": 0, "x1": 8, "y0": 0, "y1": 16},
                "affects": ["regrowth", "spawn"],
                "target_mult": {"regrowth": 2.5, "spawn": 0.0},
                "timing": {"duration_steps": 10, "ramp_steps": 0, "recovery_steps": 0},
            }
        ],
        "schedule": {
            "mode": "explicit",
            "explicit": [
                {
                    "region_id": "left",
                    "start_step": 0,
                    "target_regrowth": 5.0,
                    "duration_steps": 10,
                }
            ],
        },
    }
    sys_d = SpatialDroughtSystem(width=16, height=16, enabled=True, spec=spec, base_seed=7, run_dir=None)
    reg_map, spn_map = sys_d.step(0)

    # Now spawn food in biome mode with drought_spawn_mult_map zeroing left half.
    cfg_bio = EnvConfig(
        width=16,
        height=16,
        enable_biomes=True,
        biome_safe_food_mult=1.0,
        biome_wild_food_mult=1.0,
        food_spawn_per_step=100,
        max_food=256,
        spatial_droughts_enable=True,
    )
    env_bio = make_env(cfg_bio, seed=42)
    env_bio.biome_grid[:, :] = BIOME_SAFE
    env_bio.biome_grid[0, 0] = BIOME_WILD  # ensure both biomes non-empty
    env_bio.drought_regrowth_mult_map = np.ones((16, 16), dtype=np.float32)
    env_bio.drought_spawn_mult_map = np.ones((16, 16), dtype=np.float32)
    env_bio.drought_spawn_mult_map[:, :8] = 0.0  # block left half completely
    env_bio.spawn_food()
    left_food_bio = int((env_bio.grid[:, :8] == FOOD).sum())
    right_food_bio = int((env_bio.grid[:, 8:] == FOOD).sum())

    cfg_nobio = EnvConfig(
        width=16,
        height=16,
        enable_biomes=False,
        food_spawn_per_step=100,
        max_food=256,
        spatial_droughts_enable=True,
    )
    env_nobio = make_env(cfg_nobio, seed=42)
    env_nobio.drought_regrowth_mult_map = np.ones((16, 16), dtype=np.float32)
    env_nobio.drought_spawn_mult_map = np.ones((16, 16), dtype=np.float32)
    env_nobio.drought_spawn_mult_map[:, :8] = 0.0
    env_nobio.spawn_food()
    left_food_nobio = int((env_nobio.grid[:, :8] == FOOD).sum())
    right_food_nobio = int((env_nobio.grid[:, 8:] == FOOD).sum())

    return {
        "allow_gt1_false_region_clamped_reg_mult": float(sys_d._regions["left"].target_regrowth),
        "allow_gt1_false_explicit_override_actual_reg_mult_left": float(reg_map[0, 0]),
        "biome_mode_left_food_when_spawn_mult_0": left_food_bio,
        "biome_mode_right_food": right_food_bio,
        "nonbiome_mode_left_food_when_spawn_mult_0": left_food_nobio,
        "nonbiome_mode_right_food": right_food_nobio,
    }


def test_spawn_food_breaks_patch_and_eed_frozen() -> dict:
    """food.py spawn_food() injects phantom binary food into patch_food_amount even under EED frozen."""
    cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=False,
        food_spawn_per_step=16,
        max_food=16,
        patch_world_enable=True,
        patch_food_amount_max=1.0,
        patch_food_amount_initial_food_cell_value=1.0,
        patch_food_presence_threshold=0.5,
        respec0b_resource_specialization_enable=True,
        respec0b_resource_class_mode="vertical_split_ab",
        eed_resource_impact_enable=True,
        eed_ecology_frozen_enable=True,
        eed_resource_a_initial_amount=0.0,
        eed_resource_b_initial_amount=0.0,
        eed_resource_a_capacity=1.0,
        eed_resource_b_capacity=1.0,
    )
    env = make_env(cfg)
    env.grid.fill(EMPTY)
    env.patch_food_amount.fill(0.0)
    env.spawn_food()
    grid_food_after_spawn = int((env.grid == FOOD).sum())
    patch_sum_after_spawn = float(env.patch_food_amount.sum())
    eed_sum_after_spawn = float(env.eed_resource_a_amount.sum() + env.eed_resource_b_amount.sum())
    # Attempt to gather at (0, 0) where env.grid shows FOOD!
    env.add_agent(0, pos=(0, 0))
    fg = np.zeros((1,), dtype=np.float32)
    any_gain, harvest_total = apply_respec0b_resource_gather(
        env, np.array([0], dtype=np.int32), np.array([ACT_GATHER], dtype=np.int32),
        np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), fg,
    )
    # Also non-frozen EED: settle overwrites patch_food_amount back to EED stock
    cfg2 = EnvConfig(
        width=4,
        height=4,
        enable_biomes=False,
        food_spawn_per_step=16,
        max_food=16,
        patch_world_enable=True,
        respec0b_resource_specialization_enable=True,
        eed_resource_impact_enable=True,
        eed_ecology_frozen_enable=False,
        eed_resource_a_initial_amount=0.0,
        eed_resource_b_initial_amount=0.0,
        eed_resource_a_renewal_per_step=0.0,
        eed_resource_b_renewal_per_step=0.0,
    )
    env2 = make_env(cfg2)
    env2.spawn_food()
    patch_sum_nonfrozen_after_spawn = float(env2.patch_food_amount.sum())
    settle_eed_resource_impact(env2)
    patch_sum_nonfrozen_after_settle = float(env2.patch_food_amount.sum())
    return {
        "frozen_grid_food_after_spawn": grid_food_after_spawn,
        "frozen_patch_food_sum_after_spawn": patch_sum_after_spawn,
        "frozen_eed_stock_sum_after_spawn": eed_sum_after_spawn,
        "frozen_gather_result_at_visible_food": {"any_gain": int(any_gain), "harvest": float(harvest_total), "food_gained": float(fg[0])},
        "nonfrozen_patch_sum_after_spawn": patch_sum_nonfrozen_after_spawn,
        "nonfrozen_patch_sum_after_settle": patch_sum_nonfrozen_after_settle,
    }


def test_reproduction_no_refund_on_add_agent_value_error() -> dict:
    """runner_ticks_reproduction.py:2274 does not refund parent energy/cooldown/offspring_count on ValueError."""
    env_cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=False,
        enable_injury=False,
        enable_scar=False,
        reproduce_requires_mate=False,
        reproduce_parent_energy_share=0.25,
        reproduce_min_energy_buffer=10.0,
        reproduce_cooldown_steps=35,
        reproduce_try_prob=1.0,
    )
    sim_cfg = SimConfig()
    env = make_env(env_cfg)
    env.add_agent(0, pos=(1, 1))

    # Occupy the spawn cell inside add_agent right after candidate selection to force ValueError
    orig_add_agent = env.add_agent

    def _failing_add_agent(agent_id, pos=None, **kwargs):
        raise ValueError("Cell occupied")

    env.add_agent = _failing_add_agent

    class _DummyRunner(TickReproductionMixin):
        pass

    parent = types.SimpleNamespace(
        agent_id=0,
        alive=True,
        energy=100.0,
        health=10.0,
        injury=0.0,
        scar=0.0,
        repro_cooldown=0,
        genome=types.SimpleNamespace(reproduction_threshold=50.0),
        stats=types.SimpleNamespace(offspring_count=0, first_repro_step=None, survival_steps=10),
    )

    class _DummyPop:
        def __init__(self):
            self.agents = {0: parent}

        def make_child(self, p1, p2, child_energy, buckets=None):
            child = types.SimpleNamespace(
                agent_id=99,
                alive=True,
                energy=child_energy,
                health=10.0,
                injury=0.0,
                scar=0.0,
                rest_streak=0,
                stats=types.SimpleNamespace(parent_ids=(p1.agent_id, p2.agent_id)),
            )
            self.agents[99] = child
            return child

    r = _DummyRunner()
    r.env_cfg = env_cfg
    r.sim_cfg = sim_cfg
    r.env = env
    r.pop = _DummyPop()
    r.np_rng = np.random.default_rng(0)
    r._birth_pre_cooldown_gen = 0
    r._birth_pre_no_mate_gen = 0
    r._birth_precheck_no_mate_gen = 0
    r._birth_fail_no_mate_gen = 0
    r._birth_fail_no_space_gen = 0
    r._birth_fail_buffer_gen = 0
    r._birth_attempts_gen = 0
    r._sync_bank_for_agents = lambda *a, **k: None
    r.behavior_logger = types.SimpleNamespace(register_agent=lambda *a, **k: None)

    succ, fail = r._handle_births([parent], 0, 0, {})
    return {
        "successful_births": succ,
        "failed_births": fail,
        "parent_energy_before": 100.0,
        "parent_energy_after": float(parent.energy),
        "energy_lost": float(100.0 - parent.energy),
        "parent_offspring_count_after": int(parent.stats.offspring_count),
        "parent_repro_cooldown_after": int(parent.repro_cooldown),
        "parent_first_repro_step_after": parent.stats.first_repro_step,
        "child_still_in_pop": 99 in r.pop.agents,
    }


def test_runnercore32_slot_vs_agent_id_confusion() -> dict:
    """runner_ticks_reproduction.py:1045 reads slot handles from agent_grid as biological agent_ids."""
    env_cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=False,
        enable_injury=False,
        enable_scar=False,
        reproduce_requires_mate=True,
        reproduce_parent_energy_share=0.25,
        reproduce_min_energy_buffer=10.0,
        reproduce_cooldown_steps=0,
        reproduce_try_prob=1.0,
    )
    sim_cfg = SimConfig(runnercore32_full_birth_inline_grid_scan_enable=True)
    env = make_env(env_cfg)
    # Create agent 0 in slot 0, remove it, reuse slot 0 for agent 10.
    # Agent 1 sits at (1, 1); agent 10 sits adjacent at (1, 2) in slot 0!
    # Meanwhile agent 0 (dead) is gone, OR put agent 2 in slot 0? Let's put agent 1 at (1,1) in slot 1,
    # agent 5 (eligible) far away at (3,3) in slot 5, and wait: put agent 5 at (3,3) and reuse slot 5 for agent 20!
    env.add_agent(0, pos=(0, 0), slot=0, slot_token=1)
    env.remove_agent(0, slot=0, slot_token=1)
    env.add_agent(10, pos=(1, 2), slot=0, slot_token=2)  # slot 0 holds agent 10, adjacent to agent 1!
    env.add_agent(1, pos=(1, 1), slot=1, slot_token=1)
    # Agent 10 is NOT eligible (energy=1), while a different dead/unrelated agent 0 IS put into pop dict as alive
    # (or simulate a live agent whose biological ID equals the recycled slot handle!).
    def _mk(aid, e, y, x):
        return types.SimpleNamespace(
            agent_id=aid,
            alive=True,
            energy=e,
            health=10.0,
            injury=0.0,
            scar=0.0,
            repro_cooldown=0,
            genome=types.SimpleNamespace(reproduction_threshold=50.0),
            stats=types.SimpleNamespace(offspring_count=0, first_repro_step=None, survival_steps=10),
        )

    # Reconstruct: slot 0 recycled for agent 10 (adj to agent 1, ineligible energy=1).
    # Actually make agent 0 alive in slot 6 at (3,3) (far away, eligible energy=100)!
    env.add_agent(0, pos=(3, 3), slot=6, slot_token=1)
    p1 = _mk(1, 100.0, 1, 1)
    p10 = _mk(10, 1.0, 1, 2)
    p0_far = _mk(0, 100.0, 3, 3)

    class _DummyRunner(TickReproductionMixin):
        pass

    class _DummyPop:
        def __init__(self):
            self.agents = {1: p1, 10: p10, 0: p0_far}

        def make_child(self, a, b, ce, buckets=None):
            c = types.SimpleNamespace(
                agent_id=99, alive=True, energy=ce, health=10.0, injury=0.0, scar=0.0, rest_streak=0,
                stats=types.SimpleNamespace(parent_ids=(a.agent_id, b.agent_id)),
            )
            self.agents[99] = c
            return c

    r = _DummyRunner()
    r.env_cfg = env_cfg
    r.sim_cfg = sim_cfg
    r.env = env
    r.pop = _DummyPop()
    r.np_rng = np.random.default_rng(0)
    r._birth_pre_cooldown_gen = 0
    r._birth_pre_no_mate_gen = 0
    r._birth_precheck_no_mate_gen = 0
    r._birth_fail_no_mate_gen = 0
    r._birth_fail_no_space_gen = 0
    r._birth_fail_buffer_gen = 0
    r._birth_attempts_gen = 0
    r._sync_bank_for_agents = lambda *a, **k: None
    r.behavior_logger = types.SimpleNamespace(register_agent=lambda *a, **k: None)

    true_adj_of_1 = env.adjacent_agent_ids(1)
    succ, fail = r._handle_births([p1], 0, 0, {})
    child = r.pop.agents.get(99)
    return {
        "true_adjacent_ids_of_agent_1": true_adj_of_1,
        "agent_grid_at_1_2_slot_handle": int(env.agent_grid[1, 2]),
        "far_agent_0_pos": [int(env.agent_pos_y[0]), int(env.agent_pos_x[0])],
        "manhattan_distance_parent1_to_selected_mate0": abs(1 - 3) + abs(1 - 3),
        "successful_births": succ,
        "child_parent_ids": list(child.stats.parent_ids) if child is not None else None,
        "ineligible_adj_agent_10_energy": float(p10.energy),
        "far_agent_0_energy_after": float(p0_far.energy),
    }


def test_respec0b_fixed_return_on_tiny_harvest() -> dict:
    """patch_world.py:926 awards full resource_return even on partial harvest."""
    cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=False,
        patch_world_enable=True,
        patch_food_presence_threshold=0.0,
        patch_food_gather_amount=1.0,
        respec0b_resource_specialization_enable=True,
        respec0b_resource_class_mode="all_b",
        respec0b_resource_b_handling_threshold=0.5,
        respec0b_resource_b_return=1.50,
    )
    env = make_env(cfg)
    env.patch_food_amount[1, 1] = 0.001
    env.add_agent(0, pos=(1, 1))
    fg = np.zeros((1,), dtype=np.float32)
    any_gain, harvest_total = apply_respec0b_resource_gather(
        env, np.array([0], dtype=np.int32), np.array([ACT_GATHER], dtype=np.int32),
        np.array([1], dtype=np.int32), np.array([1], dtype=np.int32), fg,
    )
    return {
        "cell_amount_before": 0.001,
        "gather_amount_cfg": 1.0,
        "harvested": float(harvest_total),
        "food_energy_gained": float(fg[0]),
        "effective_energy_per_unit_food": float(fg[0] / harvest_total),
    }


def test_shock_off_by_one_duration() -> dict:
    """runner_shock.py returns True without decrementing on trigger tick -> d+1 active gens."""
    class _DummyShock(ShockMixin):
        pass

    s = _DummyShock()
    s.sim_cfg = types.SimpleNamespace(
        shock_pulsed=True,
        shock_brutal_min=2,
        shock_brutal_max=2,
        shock_calm_min=2,
        shock_calm_max=2,
    )
    import random
    s.rng_manager = types.SimpleNamespace(policy_py=random.Random(0))
    pulsed = [s._shock_active(g) for g in range(10)]

    s2 = _DummyShock()
    s2.sim_cfg = SimConfig(
        shock_start_prob=1.0,
        shock_duration_min=2,
        shock_duration_max=2,
        shock_cooldown_min=2,
        shock_cooldown_max=2,
    )
    s2.rng_manager = types.SimpleNamespace(policy_py=random.Random(0))
    stoch = [s2._shock_active(g) for g in range(10)]
    return {
        "pulsed_configured_brutal2_calm2": pulsed,
        "pulsed_first_active_run_len": sum(1 for x in pulsed[:4] if x),
        "stochastic_configured_dur2_cd2": stoch,
        "stochastic_first_active_run_len": sum(1 for x in stoch[:4] if x),
    }


def test_gru_upkeep_and_maintenance_clamp_alive_and_energy_collected_inflation() -> dict:
    """runner_ticks_env_apply.py:814,1581 & runner_ticks_maintenance.py:147,153."""
    env_cfg = EnvConfig(
        width=4,
        height=4,
        enable_biomes=False,
        enable_injury=False,
        enable_scar=False,
        enable_combat=False,
        max_energy=100.0,
        food_energy=20.0,
        gather_cost=0.0,
        gru_cost_base=5.0,
        gru_cost_per_dim=0.0,
    )
    sim_cfg = SimConfig(
        maintenance_enable=True,
        maintenance_energy_cost=10.0,
        maintenance_opportunity_cost_coeff=0.0,
    )
    env = make_env(env_cfg)
    env.grid[1, 1] = FOOD
    env.add_agent(0, pos=(1, 1))
    env.add_agent(1, pos=(2, 2))

    class _DummyRunner(TickEnvApplyMixin, TickMaintenanceMixin):
        pass

    a0 = types.SimpleNamespace(
        agent_id=0, alive=True, energy=100.0, health=10.0, injury=0.0, scar=0.0,
        genome=types.SimpleNamespace(use_gru=False),
        stats=types.SimpleNamespace(energy_collected=0.0, survival_steps=0),
    )
    a1 = types.SimpleNamespace(
        agent_id=1, alive=True, energy=1.0, health=10.0, injury=0.0, scar=0.0,
        genome=types.SimpleNamespace(use_gru=True, gru_hidden_dim=8, memory_dim=8),
        stats=types.SimpleNamespace(energy_collected=0.0, survival_steps=0),
    )
    r = _DummyRunner()
    r.env_cfg = env_cfg
    r.sim_cfg = sim_cfg
    r.env = env
    r.rng_manager = None
    deaths, _ = r._apply_env_tick(
        [a0, a1],
        np.array([0, 1], dtype=np.int32),
        np.array([ACT_GATHER, ACT_REST], dtype=np.int32),
        {}, 0, 0.0,
    )

    # Maintenance cost > remaining energy
    a2 = types.SimpleNamespace(
        agent_id=0, alive=True, energy=0.5, health=10.0, maintenance=None,
        stats=types.SimpleNamespace(maintenance_requests=0, maintenance_energy_spent_total=0.0, maintenance_opportunity_cost_total=0.0),
    )
    r._update_maintenance_state([a2], np.array([ACT_REST], dtype=np.int32), tick_index=0)
    return {
        "a0_food_cell_after_gather": int(env.grid[1, 1]),
        "a0_energy_before": 100.0,
        "a0_energy_after": float(a0.energy),
        "a0_reported_energy_collected": float(a0.stats.energy_collected),
        "a1_energy_before": 1.0,
        "a1_energy_after_gru_cost_5": float(a1.energy),
        "a1_alive_with_zero_energy": bool(a1.alive),
        "env_tick_deaths": int(deaths),
        "a2_energy_before_maint_cost_10": 0.5,
        "a2_energy_after_maint_cost_10": float(a2.energy),
        "a2_alive_after_maint_clamp": bool(a2.alive),
        "a2_reported_maintenance_energy_spent": float(a2.stats.maintenance_energy_spent_total),
    }


def main() -> None:
    results = {
        "tier3_negative_move_cost_free_energy": test_tier3_negative_move_cost_free_energy(),
        "origin_vs_dest_move_cost_asymmetry": test_origin_vs_dest_move_cost_asymmetry(),
        "dead_attacker_still_attacks": test_dead_attacker_still_attacks(),
        "rest_charge_dead_and_divergences": test_rest_charge_dead_and_divergences(),
        "drought_ignored_in_biomes_and_explicit_gt1_bypass": test_drought_ignored_in_biomes_and_explicit_gt1_bypass(),
        "spawn_food_breaks_patch_and_eed_frozen": test_spawn_food_breaks_patch_and_eed_frozen(),
        "reproduction_no_refund_on_add_agent_value_error": test_reproduction_no_refund_on_add_agent_value_error(),
        "runnercore32_slot_vs_agent_id_confusion": test_runnercore32_slot_vs_agent_id_confusion(),
        "respec0b_fixed_return_on_tiny_harvest": test_respec0b_fixed_return_on_tiny_harvest(),
        "shock_off_by_one_duration": test_shock_off_by_one_duration(),
        "gru_upkeep_and_maintenance_clamp_alive_and_energy_collected_inflation": test_gru_upkeep_and_maintenance_clamp_alive_and_energy_collected_inflation(),
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
