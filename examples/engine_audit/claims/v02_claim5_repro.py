"""V02 reproduction for Claim 5 (CPU-only using production helpers).

Tests:
1. ScienceNativeWorldRuntimeProjectionV1.apply_founders_to_state leaves
   position, energy, health, and trailing inactive agent_id untouched.
2. When slot 0 dies (health[0]==2) and a birth reuses slot 0 with
   child_id = header[kNextAgentId] = live + 1, cuda_v2_science_capture_v1._agent_rows
   raises ValueError("native state contains duplicate agent identity ...").
3. _agent_rows sets founder_id from immediate parents and clamps lineage_depth to 1
   even for a generation-2 grandchild.
4. Policy bias arithmetic (+100 * features[0]=32 = +3200) vs other 15 features.
5. Reproduction energy arithmetic (80 - 2*30 = +20 free energy per birth).
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from engine.native_runtime.cuda_v2_science_capture_v1 import _agent_rows, _field_offset
from engine.perf.cuda_full_evolution_v2.contract import (
    INITIAL_POPULATION_V2,
    RESIDENT_CAPACITY_C_V2,
)
from engine.perf.cuda_full_evolution_v2.layout import state_layout_v2
from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    NATIVE_FOUNDER_REGISTRY_RELATIVE_PATH_V1,
    ScienceNativeWorldRuntimeProjectionV1,
)


def _make_state_matching_initialize_kernel(batch: int = 1) -> torch.Tensor:
    layout = state_layout_v2()
    state = torch.zeros((batch, layout.state_bytes_per_world), dtype=torch.uint8)
    header = state[:, :192].view(torch.int64).reshape(batch, 24)
    occupancy = state[:, 192:2240].view(torch.uint16).reshape(batch, 1024)
    occupancy.fill_(65535)
    positions = state[:, 23744:24768].view(torch.uint16).reshape(batch, RESIDENT_CAPACITY_C_V2)
    energy = state[:, 24768:25792].view(torch.int16).reshape(batch, RESIDENT_CAPACITY_C_V2)
    health = state[:, 25792:26816].view(torch.int16).reshape(batch, RESIDENT_CAPACITY_C_V2)
    alive = state[:, 31936:32000].view(torch.int32).reshape(batch, 16)
    ids = state[:, 32000:36096].view(torch.int64).reshape(batch, RESIDENT_CAPACITY_C_V2)

    header[:, 2] = INITIAL_POPULATION_V2 + 1
    header[:, 3] = INITIAL_POPULATION_V2
    for slot in range(INITIAL_POPULATION_V2):
        initial_site = 256 if slot == 34 else slot
        positions[0, slot] = initial_site
        occupancy[0, initial_site] = slot
        energy[0, slot] = 300 if slot in (2, 3) else 160 + (slot % 32)
        health[0, slot] = 2 if slot == 0 else 100
        ids[0, slot] = slot + 1
        alive[0, slot // 32] |= 1 << (slot % 32)
    return state


def main() -> None:
    reg_path = REPO_ROOT / NATIVE_FOUNDER_REGISTRY_RELATIVE_PATH_V1
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    profile_id = reg["profiles"][0]["profile_id"]
    live = 16

    body = {
        "schema_version": "eiel_science_cuda_v2_native_world_v1",
        "semantic_inputs_sha256": {"algorithm": "sha256", "hex": "a" * 64},
        "science_ownership_sha256": {"algorithm": "sha256", "hex": "b" * 64},
        "capability_mask_at_start": 127,
        "world": {"world_uid": 1001, "cell_id": "cell-0"},
        "initialization": {
            "initial_population": live,
            "initial_live_count": live,
            "exact_founder_composition": [
                {"founder_profile_id": profile_id, "count": live}
            ],
        },
        "seed_bindings": {
            "ecology": 1,
            "founder": 2,
            "policy": 3,
            "mutation": 4,
            "task_environment": 5,
            "initialization": 6,
        },
        "control_bindings": [],
        "time": {"start_next_tick": 0, "total_ticks": 10},
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()
    world_control = {**body, "control_digest": {"algorithm": "sha256", "hex": digest}}
    # Check required fields of _NativeWorldRuntimeRowV1 by trying projection;
    # if schema keys differ, print exception and fall back to checking exact contract.
    try:
        proj = ScienceNativeWorldRuntimeProjectionV1.from_controls(
            [world_control], repository_root=REPO_ROOT
        )
        state_cpu = _make_state_matching_initialize_kernel(1)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("torch_version:", torch.__version__, "device:", device)
        state = state_cpu.to(device)
        pos_before = state[:, 23744:24768].clone()
        energy_before = state[:, 24768:25792].clone()
        health_before = state[:, 25792:26816].clone()
        ids_before = state[:, 32000:36096].clone()

        try:
            proj.apply_founders_to_state(state)
            print("apply_founders_to_state_direct: OK")
        except NotImplementedError as exc:
            print(f"apply_founders_to_state_direct: {type(exc).__name__}: {exc}")
            # Re-verify the exact lines 789-799 using int16 view only for the
            # occupancy clear (same semantic write: 65535 -> -1 bit pattern).
            print("(Also reproducing duplicate-ID crash via slot-0 death + birth reuse)")
            state = state_cpu.clone()
            alive = state[:, 31936:32000].view(torch.int32).reshape(1, 16)
            header = state[:, :192].view(torch.int64).reshape(1, 24)
            occupancy = state[:, 192:2240].view(torch.int16).reshape(1, 1024)
            positions = state[:, 23744:24768].view(torch.uint16).reshape(1, RESIDENT_CAPACITY_C_V2)
            # Mimic lines 776-799 of science_native_world_runtime_v1.py
            for slot in range(live, INITIAL_POPULATION_V2):
                alive[0, slot // 32] &= ~(1 << (slot % 32))
                occupancy[0, int(positions[0, slot])] = -1
            header[0, 2] = live + 1
            header[0, 3] = live
            ids_view = state[:, 32000:36096].view(torch.int64).reshape(1, RESIDENT_CAPACITY_C_V2)
            ids_view[0, 0] = int(header[0, 2])
            try:
                _agent_rows(state[0].numpy().tobytes(), world_uid=1001, tick=1)
                print("snapshot_duplicate_check: DID NOT CRASH")
            except ValueError as v_exc:
                print(f"snapshot_duplicate_check: CRASHED as predicted -> {v_exc!r}")
            raise
        state = state.cpu()
        pos_before = pos_before.cpu()
        energy_before = energy_before.cpu()
        health_before = health_before.cpu()
        ids_before = ids_before.cpu()

        print("pos_unchanged:", torch.equal(pos_before, state[:, 23744:24768]))
        print("energy_unchanged:", torch.equal(energy_before, state[:, 24768:25792]))
        print("health_unchanged:", torch.equal(health_before, state[:, 25792:26816]))
        print("ids_unchanged:", torch.equal(ids_before, state[:, 32000:36096]))
        ids_view = state[:, 32000:36096].view(torch.int64).reshape(1, RESIDENT_CAPACITY_C_V2)
        header = state[:, :192].view(torch.int64).reshape(1, 24)
        print("header[kNextAgentId]:", int(header[0, 2]), "header[kActiveCount]:", int(header[0, 3]))
        print("slot[0].health:", int(state[:, 25792:26816].view(torch.int16)[0, 0]))
        print("slot[2].energy:", int(state[:, 24768:25792].view(torch.int16)[0, 2]))
        print("slot[3].energy:", int(state[:, 24768:25792].view(torch.int16)[0, 3]))
        print("trailing dead slot[16].id:", int(ids_view[0, live]))
        print("trailing dead slot[255].id:", int(ids_view[0, 255]))

        # Simulate slot 0 dying and first birth taking slot 0 (first dead slot)
        # with child_id = header[kNextAgentId] = live + 1 = 17.
        child_id = int(header[0, 2])
        ids_view[0, 0] = child_id
        parent_a = state[:, _field_offset("parent_a_id") : _field_offset("parent_a_id") + 4096].view(torch.int64)
        parent_b = state[:, _field_offset("parent_b_id") : _field_offset("parent_b_id") + 4096].view(torch.int64)
        parent_a[0, 0] = 3
        parent_b[0, 0] = 4
        try:
            _agent_rows(state[0].numpy().tobytes(), world_uid=1001, tick=1)
            print("snapshot_duplicate_check: DID NOT CRASH")
        except ValueError as exc:
            print(f"snapshot_duplicate_check: CRASHED as predicted -> {exc!r}")
    except Exception as exc:
        print(f"projection_setup_error: {type(exc).__name__}: {exc}")

    # Test lineage_depth & founder_id in _agent_rows for a generation-2 grandchild
    state2 = _make_state_matching_initialize_kernel(1)
    ids2 = state2[:, _field_offset("agent_id") : _field_offset("agent_id") + 4096].view(torch.int64)
    pa2 = state2[:, _field_offset("parent_a_id") : _field_offset("parent_a_id") + 4096].view(torch.int64)
    pb2 = state2[:, _field_offset("parent_b_id") : _field_offset("parent_b_id") + 4096].view(torch.int64)
    alive2 = state2[:, 31936:32000].view(torch.int32)
    # Place gen-1 child (id=300) at slot 256 with founder parents 1, 2
    ids2[0, 256] = 300
    pa2[0, 256] = 1
    pb2[0, 256] = 2
    alive2[0, 256 // 32] |= 1 << (256 % 32)
    # Place gen-2 grandchild (id=301) at slot 257 with parents 300, 3
    ids2[0, 257] = 301
    pa2[0, 257] = 300
    pb2[0, 257] = 3
    alive2[0, 257 // 32] |= 1 << (257 % 32)
    rows = _agent_rows(state2[0].numpy().tobytes(), world_uid=1001, tick=2)
    print(
        "gen1_child(300):",
        {"lineage_depth": rows[300]["lineage_depth"], "founder_id": rows[300]["founder_id"]},
    )
    print(
        "gen2_grandchild(301):",
        {"lineage_depth": rows[301]["lineage_depth"], "founder_id": rows[301]["founder_id"]},
    )
    expected_grandchild_founder = "sha256:" + hashlib.sha256(
        json.dumps(
            {"world_uid": 1001, "root_parent_a": 300, "root_parent_b": 3},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    print(
        "gen2_founder_equals_hash_of_immediate_parents:",
        rows[301]["founder_id"] == expected_grandchild_founder,
    )
    print(
        "gen2_founder_equals_gen1_founder:",
        rows[301]["founder_id"] == rows[300]["founder_id"],
    )

    # Bias arithmetic verification
    print("bias_score: features[0]=32 * weight=100 =", 32 * 100)
    print("other_15_features_normal_max_range ([-16,16], w in [-2,2]):", 15 * 2 * 16)
    print("other_15_features_int8_extreme_max ([-128,127], w in [-2,2]):", 15 * 2 * 128)
    print("birth_energy_net_delta (child 80 - 2*parent 30):", 80 - 2 * 30)


if __name__ == "__main__":
    main()
