from __future__ import annotations

import numpy as np
import pytest

from env.env_config import EnvConfig
from env.gridworld_pkg.constants import ACT_ATTACK, ACT_MOVE_E, ACT_REST
from env.gridworld_pkg.world import GridWorld


def _combat_step(agent_ids: tuple[int, int]):
    cfg = EnvConfig(width=4, height=4, view_radius=1)
    cfg.enable_biomes = False
    cfg.enable_combat = True
    cfg.enable_injury = False
    cfg.enable_scar = False
    cfg.attack_damage = 0.75
    env = GridWorld(cfg, seed=17, rng=np.random.default_rng(17))
    env.action_consequence_telemetry_enable = True
    env.add_agent(agent_ids[0], pos=(1, 1), slot=1, slot_token=1)
    env.add_agent(agent_ids[1], pos=(1, 2), slot=0, slot_token=1)
    ids = np.asarray(agent_ids, dtype=np.int64)
    observations = env.get_local_observations(ids)
    outputs = env.step_agents_batch(
        ids,
        np.asarray([ACT_ATTACK, ACT_REST], dtype=np.int32),
        np.asarray([10.0, 10.0], dtype=np.float32),
        np.asarray([5.0, 4.0], dtype=np.float32),
        np.zeros((2,), dtype=np.float32),
    )
    return env, observations, outputs


def test_combat_sparse_identity_relabel_preserves_behavior_and_observations() -> None:
    low_env, low_observations, low_outputs = _combat_step((0, 1))
    high_env, high_observations, high_outputs = _combat_step((100_001, 100_000))

    np.testing.assert_array_equal(high_observations, low_observations)
    for high, low in zip(high_outputs, low_outputs, strict=True):
        np.testing.assert_array_equal(high, low)

    low_event = low_env.last_attack_consequence_events
    high_event = high_env.last_attack_consequence_events
    assert len(low_event) == len(high_event) == 1
    assert low_event[0]["attack_accepted"] is high_event[0]["attack_accepted"] is True
    assert low_event[0]["target_id"] == 1
    assert high_event[0]["target_id"] == 100_000
    assert low_event[0]["target_health_after"] == high_event[0]["target_health_after"]

    assert low_env._step_combat_lookup_ids.shape == (2,)
    assert high_env._step_combat_lookup_ids.shape == (2,)
    assert high_env._step_combat_lookup_ids.size < int(
        high_env._step_combat_lookup_ids[-1]
    )
    assert not hasattr(high_env, "_step_id_to_idx")
    assert high_env.agent_alive.shape == low_env.agent_alive.shape
    assert high_env.slot_to_agent_id.shape == low_env.slot_to_agent_id.shape
    assert int(high_env.agent_grid[1, 1]) == 1
    assert int(high_env.agent_grid[1, 2]) == 0
    assert int(high_env.slot_to_agent_id[int(high_env.agent_grid[1, 1])]) == 100_001
    assert int(high_env.slot_to_agent_id[int(high_env.agent_grid[1, 2])]) == 100_000


def test_combat_near_int32_boundary_preserves_shape_and_behavior() -> None:
    low_env, low_observations, low_outputs = _combat_step((0, 1))
    high_a = int(np.iinfo(np.int32).max)
    high_b = high_a - 1
    high_env, high_observations, high_outputs = _combat_step((high_a, high_b))

    np.testing.assert_array_equal(high_observations, low_observations)
    for high, low in zip(high_outputs, low_outputs, strict=True):
        np.testing.assert_array_equal(high, low)
    assert high_env.agent_alive.shape == low_env.agent_alive.shape
    assert high_env.slot_to_agent_id.shape == low_env.slot_to_agent_id.shape
    assert int(high_env.agent_grid[1, 1]) == 1
    assert int(high_env.agent_grid[1, 2]) == 0
    assert int(high_env.slot_to_agent_id[int(high_env.agent_grid[1, 1])]) == high_a
    assert int(high_env.slot_to_agent_id[int(high_env.agent_grid[1, 2])]) == high_b
    assert high_env.last_attack_consequence_events[0]["target_id"] == high_b


def test_world_slot_reuse_rejects_stale_token_and_resolves_new_high_id() -> None:
    cfg = EnvConfig(width=3, height=3, view_radius=1)
    env = GridWorld(cfg, seed=23, rng=np.random.default_rng(23))
    shadow_shape = env.agent_alive.shape

    env.add_agent(100_000, pos=(1, 1), slot=0, slot_token=1)
    assert env._resolve_world_slot(100_000, require_alive=True) == (0, 1)
    assert env.adjacent_agent_ids(100_000) == []
    env.remove_agent(100_000, slot=0, slot_token=1)

    with pytest.raises(RuntimeError, match="stale world slot token"):
        env.add_agent(100_001, pos=(1, 1), slot=0, slot_token=1)

    env.add_agent(100_001, pos=(1, 1), slot=0, slot_token=2)
    assert env._resolve_world_slot(100_001, require_alive=True) == (0, 2)
    with pytest.raises(RuntimeError, match="stale world removal identity"):
        env.remove_agent(100_000, slot=0, slot_token=1)
    assert env._resolve_world_slot(100_001, require_alive=True) == (0, 2)
    env.add_agent(100_001)
    assert env.get_local_observation(100_001).shape == (3, 3)
    assert int(env.agent_grid[1, 1]) == 0
    assert int(env.slot_to_agent_id[int(env.agent_grid[1, 1])]) == 100_001
    assert env.agent_alive.shape == shadow_shape

    unused_slot_before = env._world_slot_snapshot(1)
    with pytest.raises(ValueError, match="Cell occupied"):
        env.add_agent(100_002, pos=(1, 1), slot=1, slot_token=1)
    assert env._world_slot_snapshot(1) == unused_slot_before

    env.step_agents_batch(
        np.asarray([100_001], dtype=np.int64),
        np.asarray([ACT_MOVE_E], dtype=np.int32),
        np.asarray([10.0], dtype=np.float32),
        np.asarray([5.0], dtype=np.float32),
        np.zeros((1,), dtype=np.float32),
    )
    assert env._world_slot_snapshot(0)[2:4] == (1, 2)
    assert int(env.agent_grid[1, 2]) == 0
    assert int(env.slot_to_agent_id[int(env.agent_grid[1, 2])]) == 100_001

    with pytest.raises(RuntimeError, match="matches=0"):
        env._resolve_world_slot(100_000)

    env.slot_to_agent_id[0] = 100_002
    with pytest.raises(RuntimeError, match="world reverse resolver mismatch"):
        env._resolve_world_slot(100_001)


def test_remove_agent_releases_reserved_unplaced_world_membership() -> None:
    cfg = EnvConfig(width=3, height=3)
    env = GridWorld(cfg, seed=43, rng=np.random.default_rng(43))
    env._bind_world_slot(100_000, slot=0, slot_token=1)

    assert env._resolve_world_slot(100_000) == (0, 1)
    assert env.agent_world_alive_by_slot[0] is np.False_

    env.remove_agent(100_000, slot=0, slot_token=1)

    assert env._agent_id_to_world_slot == {}
    assert int(env.slot_to_agent_id[0]) == -1
    assert int(env.slot_tokens[0]) == 1
    env._bind_world_slot(100_001, slot=0, slot_token=2)
    assert env._resolve_world_slot(100_001) == (0, 2)


def test_step_rejects_agent_ids_outside_signed_int32_before_narrowing() -> None:
    cfg = EnvConfig(width=2, height=2)
    env = GridWorld(cfg, seed=19, rng=np.random.default_rng(19))

    with pytest.raises(ValueError, match="signed int32 range"):
        env.step_agents_batch(
            np.asarray([np.iinfo(np.int32).max + 1], dtype=np.int64),
            np.asarray([ACT_REST], dtype=np.int32),
            np.ones((1,), dtype=np.float32),
            np.ones((1,), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
        )


def test_add_agent_rejects_agent_id_above_signed_int32_before_grid_write() -> None:
    cfg = EnvConfig(width=2, height=2)
    env = GridWorld(cfg, seed=29, rng=np.random.default_rng(29))
    before = env.agent_grid.copy()

    with pytest.raises(ValueError, match="signed int32 range"):
        env.add_agent(
            int(np.iinfo(np.int32).max) + 1,
            pos=(0, 0),
            slot=0,
            slot_token=1,
        )

    np.testing.assert_array_equal(env.agent_grid, before)


def test_invalid_batch_cannot_update_occupancy() -> None:
    env, _, _ = _combat_step((0, 1))
    original = env.agent_grid.copy()
    values = np.ones(2, dtype=np.float32)
    actions = np.zeros(2, dtype=np.int32)
    with pytest.raises(ValueError, match="unique"):
        env.step_agents_batch(np.array([0, 0]), actions, values, values, values)
    with pytest.raises(ValueError, match="actions must have shape"):
        env.step_agents_batch(np.array([0, 1]), actions[:1], values, values, values)
    np.testing.assert_array_equal(env.agent_grid, original)


def test_dead_attacker_cannot_take_a_combat_turn() -> None:
    env, _, _ = _combat_step((0, 1))
    died, _, health, *_ = env.step_agents_batch(
        np.array([0, 1]), np.array([ACT_ATTACK, ACT_REST]),
        np.full(2, 10.0, dtype=np.float32),
        np.array([0.0, 0.5], dtype=np.float32),
        np.zeros(2, dtype=np.float32),
    )
    assert died.tolist() == [True, False]
    assert health[1] == 0.5


def _crossing():
    cfg = EnvConfig(
        width=4, height=4, enable_biomes=False, move_cost=0.2,
        migration_pressure_enable=True,
        tier3_regions_spec={"mode": "grid", "grid": {"region_rows": 1, "region_cols": 2}},
        tier3_movement_cost_map={"enable": True, "base_move_cost": 1.0, "cost_by_region": [1.0, 0.0]},
    )
    env = GridWorld(cfg, seed=17, rng=np.random.default_rng(17))
    env.add_agent(0, pos=(1, 1))
    return env


def _step_east(env):
    return env.step_agents_batch(
        np.array([0]), np.array([ACT_MOVE_E]), np.array([50.0]), np.array([10.0]), np.zeros(1),
    )


def test_tier3_discount_cannot_pay_more_than_move_cost():
    env = _crossing()
    _, energy, _, food_gained, *_ = _step_east(env)
    assert env.agent_pos_x[0] == 2
    assert food_gained[0] == 0.0
    assert energy[0] == 50.0
    assert env.tier3_last_step_stats["extra_move_cost_sum"] == pytest.approx(-0.2)


@pytest.mark.parametrize("case", ["nan_base", "negative", "invalid_region", "shape"])
def test_tier3_invalid_region_or_price_rejected_before_move(case):
    env = _crossing()
    grid = env.agent_grid.copy()
    if case == "nan_base":
        env.cfg.tier3_movement_cost_map["base_move_cost"] = np.nan
    elif case == "negative":
        env.cfg.tier3_movement_cost_map["cost_by_region"] = [1.0, -1.0]
    elif case == "invalid_region":
        env.tier3_region_id_grid[1, 2] = 2
    else:
        env.tier3_region_id_grid = np.zeros((1, 1), dtype=np.int32)
    with pytest.raises(ValueError, match="Tier 3"):
        _step_east(env)
    np.testing.assert_array_equal(env.agent_grid, grid)
    assert env.agent_pos_x[0] == 1


@pytest.mark.parametrize("biomes", [True, False])
@pytest.mark.parametrize("entire_grid", [True, False])
def test_spawn_respects_drought_exclusion_in_every_biome(biomes, entire_grid):
    from env.gridworld_pkg.constants import EMPTY, FOOD
    cfg = EnvConfig(
        width=16, height=16, enable_biomes=biomes, food_spawn_per_step=100, max_food=256,
        spatial_droughts_enable=True,
    )
    env = GridWorld(cfg, seed=42, rng=np.random.default_rng(42))
    env.grid.fill(EMPTY)
    env.drought_spawn_mult_map = np.ones_like(env.grid, dtype=np.float32)
    width = 16 if entire_grid else 8
    env.drought_spawn_mult_map[:, :width] = 0.0
    env.spawn_food()
    assert not np.any(env.grid[:, :width] == FOOD)
    if not entire_grid:
        assert np.any(env.grid[:, width:] == FOOD)


@pytest.mark.parametrize("allow_gt1, expected", [(False, 1.0), (True, 4.0)])
def test_explicit_drought_target_respects_composition(allow_gt1, expected):
    from env.gridworld_pkg.spatial_droughts import SpatialDroughtSystem
    spec = {
        "composition": {"stack_rule": "multiply", "allow_gt1": allow_gt1},
        "regions": [{"id": "all", "affects": ["regrowth", "spawn"]}],
        "schedule": {"mode": "explicit", "explicit": [{
            "region_id": "all", "start_step": 0, "duration_steps": 10,
            "target_regrowth": 4.0, "target_spawn": 4.0,
        }]},
    }
    system = SpatialDroughtSystem(width=4, height=4, enabled=True, spec=spec, base_seed=7, run_dir=None)
    for multiplier in system.step(0):
        assert np.all(multiplier == expected)


@pytest.mark.parametrize("frozen", [False, True])
def test_binary_spawn_cannot_overwrite_authoritative_eed_stocks(frozen):
    from env.gridworld_pkg.constants import EMPTY, FOOD
    cfg = EnvConfig(
        width=4, height=4, enable_biomes=False, food_spawn_per_step=16, max_food=16,
        patch_world_enable=True, respec0b_resource_specialization_enable=True,
        eed_resource_impact_enable=True, eed_ecology_frozen_enable=frozen,
        eed_resource_a_initial_amount=0.0, eed_resource_b_initial_amount=0.0,
    )
    env = GridWorld(cfg, seed=17, rng=np.random.default_rng(17))
    env.grid.fill(EMPTY)
    env.patch_food_amount.fill(0.0)
    before = env.rng.bit_generator.state
    env.spawn_food()
    assert not np.any(env.grid == FOOD)
    assert not np.any(env.patch_food_amount)
    assert env.rng.bit_generator.state == before


def test_nonfinite_energy_and_health_cannot_survive_or_attack():
    env, _, _ = _combat_step((0, 1))
    env.cfg.injury_max = np.inf
    env.cfg.enable_injury = True
    died, energy, health, *_ = env.step_agents_batch(
        np.array([0, 1]), np.array([ACT_ATTACK, ACT_REST]),
        np.array([np.nan, 10.0]), np.array([5.0, np.nan]), np.zeros(2),
    )
    assert died.tolist() == [True, True]
    assert np.all(np.isfinite(energy)) and np.all(np.isfinite(health))
