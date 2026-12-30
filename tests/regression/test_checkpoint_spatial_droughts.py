"""Portable spatial drought continuation through a fresh v2 checkpoint."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from simulation.checkpoint_bundle_v2 import (
    CheckpointStrictError,
    _apply_world,
    _export_world,
    checkpoint_bundle_v2_apply,
    checkpoint_bundle_v2_load,
    checkpoint_bundle_v2_save,
)
from simulation.checkpoint_droughts import _digest, export_droughts
from tests.evolvability.phase_e.test_e1_metrics_engine import _make_sim


def _configure(sim, *, mode="stochastic", seed=920, run_dir=None) -> None:
    env = sim.env
    env.cfg.spatial_droughts_enable = True
    env.cfg.spatial_droughts_spec = {
        "regions": [{
            "id": "north",
            "bounds": {"y1": 4},
            "target_mult": {"regrowth": 0.13, "spawn": 0.28},
            "affects": ["regrowth", "spawn"],
            "timing": {"duration_steps": 4, "ramp_steps": 1, "recovery_steps": 2},
        }],
        "schedule": {
            "mode": mode,
            "explicit": [
                {"region_id": "north", "start_step": 8},
                {"region_id": "north", "start_step": 0},
            ],
            "stochastic": {"expected_events_per_10k_steps": 10000, "min_gap_steps": 8},
        },
    }
    env._init_spatial_droughts(run_dir=run_dir, base_seed=seed)


@pytest.mark.parametrize("mode", ["explicit", "stochastic"])
def test_resume_preserves_maps_events_cooldowns_and_future_steps(tmp_path: Path, mode: str) -> None:
    source = _make_sim(tmp_path / "source", seed=920, generations=1)
    source.run(start_gen=0, skip_init=False)
    _configure(source, mode=mode)
    for step in range(4):
        source.env.spatial_droughts_step(step)
    assert source.env.drought_regrowth_mult_map.min() < 0.2
    assert source.env.drought_spawn_mult_map.min() < 0.3
    before = export_droughts(source.env)
    bundle = tmp_path / "bundle"
    checkpoint_bundle_v2_save(source, str(bundle), generation_index=1)
    payload = checkpoint_bundle_v2_load(str(bundle))
    assert payload["world"]["spatial_droughts"] == before

    target = _make_sim(tmp_path / "target", seed=920, generations=1)
    destination = tmp_path / "fresh"
    _configure(target, mode=mode, run_dir=str(destination))
    events_log = destination / "droughts" / "drought_events.jsonl"
    log_before = events_log.read_bytes() if events_log.exists() else None
    try:
        checkpoint_bundle_v2_apply(target, payload)
        assert export_droughts(target.env) == before
        assert target.env.drought_regrowth_mult_map is target.env._spatial_droughts._regrowth_map
        assert target.env.drought_spawn_mult_map is target.env._spatial_droughts._spawn_map
        assert (events_log.read_bytes() if events_log.exists() else None) == log_before
        for step in range(4, 20):
            source.env.spatial_droughts_step(step)
            target.env.spatial_droughts_step(step)
            assert export_droughts(target.env) == export_droughts(source.env)
        if mode == "stochastic":
            events = target.env._spatial_droughts._events
            assert [event.start_step for event in events] == [0, 8, 16]
            assert target.env._spatial_droughts._last_start_by_region == {"north": 16}
    finally:
        target.env.spatial_droughts_close()


def test_restore_refuses_absent_mismatched_and_internally_inconsistent_drought_state(tmp_path: Path) -> None:
    sim = _make_sim(tmp_path / "target", seed=920, generations=1)
    disabled = _export_world(sim)
    assert "spatial_droughts" not in disabled
    _configure(sim)
    sim.env.spatial_droughts_step(2)
    world = _export_world(sim)
    with pytest.raises(CheckpointStrictError, match="missing spatial drought state"):
        _apply_world(sim, disabled)
    for field, value in (
        ("base_seed", 921),
        ("next_event_id", True),
        ("last_start_by_region", {"north": 3}),
        ("spawn_f32le_hex", "00"),
        ("regrowth_f32le_hex", np.full((10, 10), np.inf, dtype="<f4").tobytes().hex()),
    ):
        changed = copy.deepcopy(world)
        row = changed["spatial_droughts"]
        row[field] = value
        del row["state_sha256"]
        row["state_sha256"] = _digest(row)
        with pytest.raises(CheckpointStrictError, match="spatial drought"):
            _apply_world(sim, changed)
    sim.env.spatial_droughts_step(15)
    later = export_droughts(sim.env)
    with pytest.raises(CheckpointStrictError, match="history conflicts"):
        _apply_world(sim, world)
    assert export_droughts(sim.env) == later
    sim.env.spatial_droughts_enable = False
    with pytest.raises(CheckpointStrictError, match="disabled"):
        _apply_world(sim, world)


def test_stochastic_continuation_across_living_ticks(tmp_path: Path) -> None:
    source = _make_sim(tmp_path / "source", seed=920, generations=1)
    _configure(source)
    source.run(start_gen=0, skip_init=False)
    assert source.env._spatial_droughts._last_start_by_region == {"north": 0}
    assert source.env.drought_spawn_mult_map.min() < 0.3
    path = tmp_path / "mid-drought"
    checkpoint_bundle_v2_save(source, str(path), generation_index=1)
    payload = checkpoint_bundle_v2_load(str(path))
    source.sim_cfg.generations = 3
    source.run(start_gen=1, skip_init=True)
    target = _make_sim(tmp_path / "target", seed=920, generations=3)
    _configure(target)
    checkpoint_bundle_v2_apply(target, payload)
    target.run(start_gen=1, skip_init=True)
    assert source.env._spatial_droughts._last_start_by_region == {"north": 8}
    assert export_droughts(target.env) == export_droughts(source.env)
    np.testing.assert_array_equal(target.env.grid, source.env.grid)
    np.testing.assert_array_equal(target.env.agent_grid, source.env.agent_grid)
    assert target.rng_manager.capture_snapshot() == source.rng_manager.capture_snapshot()
