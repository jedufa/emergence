"""V02 reproduction for Claim 7a, 7c, and 7d (CPU-only).

Tests:
1. _cpu_capability_mask_for_runner_v1 omits 'eed'.
2. _patch_fixed_cpu_execute_adapter skips tick loop on mate_required=True, calls
   execute_wdl_jungle_context_cpu + execute_population_asexual_resident_birth_commit_cpu,
   and _patch_fixed_cpu_project_adapter hardcodes zero wdl exposure/damage metrics.
3. EnvConfig lacks enable_rest_charge while SimConfig defaults it to True.
4. GridWorld handles agent_id > max_agents cleanly (slot handle separation).
5. checkpoint_bundle_v2.py:
   - _export_world omits active SpatialDroughtSystem state/maps/cooldown timers.
   - Strict load passes with corrupted weights/agent_1.bin and empty events_hash.txt.
   - _apply_population swallows corrupt weight blob into agent.policy = None.
   - _apply_rng_snapshot swallows exceptions silently.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "engine"))

from engine.campaigns.production_engine_native_bindings import (
    _cpu_capability_mask_for_runner_v1,
    _patch_fixed_cpu_execute_adapter,
    _patch_fixed_cpu_prepare_adapter,
    _patch_fixed_cpu_project_adapter,
)
from engine.env.env_config import EnvConfig
from engine.env.gridworld_pkg.world import GridWorld
from engine.simulation import checkpoint_bundle_v2 as cb2
from engine.simulation.runner_pkg.runner_config import SimConfig


def test_claim7a() -> None:
    print("=== CLAIM 7a ===")
    runner = SimpleNamespace(
        env_cfg=SimpleNamespace(
            wdl_delayed_hazard_enable=True,
            jungle_predator_pressure_enable=True,
            eed_resource_impact_enable=True,
        ),
        sim_cfg=SimpleNamespace(genome_upgrade_v2_enable=True),
    )
    mask = dict(_cpu_capability_mask_for_runner_v1(runner))
    print("cpu_capability_mask:", mask, "has_eed:", "eed" in mask)

    class StubOwner:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.generation = 0

        def execute_generation_patch_with_population_birth_commit_cpu(self, *args):
            self.calls.append("tick_loop")
            return {"hidden_fallback": False, "committed_birth_rows": 0, "death_rows": 0, "alive_count": 1}

        def execute_wdl_jungle_context_cpu(self):
            self.calls.append("wdl_jungle_context")
            return {
                "hidden_fallback": False,
                "wdl_exposures": 7,
                "wdl_damage_total": 12.5,
                "jungle_exposures": 4,
                "jungle_damage_total": 3.25,
            }

        def execute_population_asexual_resident_birth_commit_cpu(self, max_births: int):
            self.calls.append(f"asexual_birth({max_births})")
            return {"hidden_fallback": False, "committed_birth_rows": 1}

        def execute_population_generation_turnover_cpu(self):
            self.calls.append("turnover")
            self.generation += 1
            return {
                "hidden_fallback": False,
                "next_generation": self.generation,
                "next_tick": 0,
                "alive_after": 1,
                "culled_rows": 1,
                "committed_refill_rows": 0,
            }

        def export_checkpoint_projection(self):
            return {
                "metadata": {"generation": self.generation, "tick": 0},
                "tensors": {"alive_mask": torch.tensor([True])},
            }

    owner = StubOwner()
    req = SimpleNamespace(
        owner=owner,
        import_projection={
            "metadata": {"generation": 0, "tick": 0, "reproduce_requires_mate": True},
            "tensors": {"alive_mask": torch.tensor([True])},
        },
        source_checkpoint_projection=None,
        ticks_per_generation=160,
        max_births_per_generation=4,
        ordinary_births_enabled=True,
        generation_turnover_enabled=True,
        population_size=1,
    )
    prepared = _patch_fixed_cpu_prepare_adapter(
        cell_ids=("c0",),
        per_cell_requests=(req,),
        logical_generation_count=1,
        resume_projections=None,
    )
    direct = _patch_fixed_cpu_execute_adapter(
        SimpleNamespace(),
        physical_window_arguments=prepared.physical_window_arguments,
        logical_generation_count=1,
    )
    settled = _patch_fixed_cpu_project_adapter(
        prepared, direct_result=direct, reporting_enabled=True
    )
    print("owner_calls:", owner.calls)
    print("projected_metrics:", settled.compact_result_rows[0]["metrics"])


def test_claim7c() -> None:
    print("=== CLAIM 7c ===")
    env_cfg = EnvConfig()
    sim_cfg = SimConfig()
    print("EnvConfig has enable_rest_charge:", hasattr(env_cfg, "enable_rest_charge"))
    print("SimConfig has enable_rest_charge:", hasattr(sim_cfg, "enable_rest_charge"), getattr(sim_cfg, "enable_rest_charge", None))

    cfg = EnvConfig(height=12, width=12, view_radius=1)
    world = GridWorld(cfg, seed=7, rng=np.random.default_rng(7))
    cap = int(world.slot_to_agent_id.size)
    high_id = cap + 500
    world.add_agent(high_id, pos=(2, 2), slot=0, slot_token=1)
    print(f"capacity={cap} added agent_id={high_id} grid_val={int(world.agent_grid[2, 2])} slot_to_id={int(world.slot_to_agent_id[world.agent_grid[2, 2]])}")
    world.move_agent(high_id, (2, 3))
    print(f"after move_agent({high_id}, (2,3)): pos=({int(world.agent_pos_y_by_slot[0])}, {int(world.agent_pos_x_by_slot[0])})")
    died, ne, nh, fg, ni, ns = world.step_agents_batch(
        np.array([high_id], dtype=np.int64),
        np.array([2], dtype=np.int32),
        np.array([10.0], dtype=np.float32),
        np.array([10.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
    )
    print(f"after step_agents_batch({high_id}, move_east): pos=({int(world.agent_pos_y_by_slot[0])}, {int(world.agent_pos_x_by_slot[0])}) died={died.tolist()}")


def test_claim7d() -> None:
    print("=== CLAIM 7d ===")
    # 1. Spatial drought omission from _export_world
    cfg = EnvConfig(
        height=8,
        width=8,
        view_radius=1,
        spatial_droughts_enable=True,
        spatial_droughts_spec={
            "regions": [
                {
                    "id": "r1",
                    "shape": "rect",
                    "x0": 0,
                    "y0": 0,
                    "x1": 4,
                    "y1": 4,
                    "regrowth_mult": 0.2,
                    "spawn_mult": 0.2,
                    "schedule": [{"start_step": 0, "duration": 10}],
                }
            ]
        },
    )
    try:
        world = GridWorld(cfg, seed=11, rng=np.random.default_rng(11))
        world.spatial_droughts_step(0)
        sim = SimpleNamespace(env=world)
        exported = cb2._export_world(sim)
        print(
            "drought_enabled:",
            world.spatial_droughts_enable,
            "regrowth_min:",
            float(world._spatial_droughts._regrowth_map.min()),
            "drought_keys_in_export:",
            [k for k in exported if "drought" in k.lower()],
        )
    except Exception as exc:
        print(f"drought_repro_note: {type(exc).__name__}: {exc}")

    # 2. Strict load passes with corrupted weights/agent_1.bin and empty events_hash.txt
    with tempfile.TemporaryDirectory(prefix="v02_claim7d_") as td:
        bdir = Path(td)
        (bdir / "weights").mkdir()
        (bdir / "weights" / "agent_1.bin").write_bytes(b"CORRUPTED_GARBAGE_BYTES")
        (bdir / "events_hash.txt").write_text("")
        world_obj = {"schema_version": "world_state_v3"}
        pop_obj = {"schema_version": "population_state_v2", "agents": []}
        rng_obj = {"schema_version": "rng_snapshot_v2"}
        cp_obj = {"schema_version": "control_plane_v1"}
        metrics_obj = {"schema_version": "metrics_state_v1", "collapse_streak": 0}
        for name, obj in (
            ("world.json", world_obj),
            ("population.json", pop_obj),
            ("rng_snapshot_v2.json", rng_obj),
            ("control_plane.json", cp_obj),
            ("metrics_state.json", metrics_obj),
        ):
            (bdir / name).write_bytes(cb2.canonical_json_bytes(obj))
        meta = {
            "schema_version": cb2.SCHEMA_VERSION,
            "checkpoint_id": "test-id",
            "generation_index": 0,
            "branch_id": "b0",
            "campaign_id": "c0",
            "code_commit_hash": "286085064fa74be9385f2352a5de14bbede867b2",
            "python_version": "3.14",
            "numpy_version": "2.0",
            "torch_version": "2.0",
            "submission_sequence_number": 0,
            "strict_replay_mode": False,
            "world_hash": cb2._sha256_bytes(cb2.canonical_json_bytes(world_obj)),
            "population_hash": cb2._sha256_bytes(cb2.canonical_json_bytes(pop_obj)),
            "rng_snapshot_hash": cb2._sha256_bytes(cb2.canonical_json_bytes(rng_obj)),
            "control_plane_hash": cb2._sha256_bytes(cb2.canonical_json_bytes(cp_obj)),
            "metrics_state_hash": cb2._sha256_bytes(cb2.canonical_json_bytes(metrics_obj)),
            "event_log_hash": "f" * 64,
            "wal_hash": "0" * 64,
        }
        (bdir / "metadata.json").write_bytes(cb2.canonical_json_bytes(meta))
        loaded = cb2.checkpoint_bundle_v2_load(str(bdir), strict=True)
        print(
            "strict_load_with_corrupt_weights_and_empty_events_hash:",
            "PASSED" if loaded else "FAILED",
            "events_hash_txt:",
            repr(loaded["events_hash_txt"]),
        )

    # 3. _apply_rng_snapshot swallows bad RNG manager exception silently
    class BrokenRM:
        def apply_snapshot_dict(self, data):
            raise RuntimeError("corrupt RNG snapshot!")

    sim_broken_rm = SimpleNamespace(rng_manager=BrokenRM())
    cb2._apply_rng_snapshot(sim_broken_rm, {"schema_version": "rng_snapshot_v2"})
    print("apply_rng_snapshot_with_broken_rm: SWALLOWED SILENTLY")

    # 4. _apply_population swallows corrupt weight blob into pol = None
    with tempfile.TemporaryDirectory(prefix="v02_claim7d_w_") as td:
        wdir = Path(td)
        (wdir / "agent_1.bin").write_bytes(b"NOT_A_VALID_WEIGHT_FILE")

        class FakePop:
            def __init__(self):
                self.agents = {}
                self.next_id = 1
                self.rng = None

        sim_w = SimpleNamespace(pop=FakePop(), _obs_size=4, _out=7)
        pop_obj_w = {
            "schema_version": "population_state_v2",
            "next_id": 2,
            "agents": [{"agent_id": 1, "genome": {}, "energy": 10.0, "health": 10.0}],
        }
        try:
            cb2._apply_population(sim_w, pop_obj_w, weights_dir=str(wdir))
            print("apply_population_corrupt_weight_policy:", sim_w.pop.agents[1].policy)
        except Exception as exc:
            print(f"apply_population_corrupt_weight_error: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    test_claim7a()
    test_claim7c()
    test_claim7d()
