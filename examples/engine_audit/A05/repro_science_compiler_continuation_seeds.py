#!/usr/bin/env python3
"""A05 Repro 6: Science compiler / runtime seed propagation & continuation seeds.

Checks:
1. ScienceNativeWorldRuntimeProjectionV1._runtime_row silently maps missing seed keys to 0.
2. ScienceNativeWorldRuntimeProjectionV1._runtime_row drops 'intervention' seed owner entirely.
3. ScienceNativeWorldRuntimeProjectionV1._runtime_row maps 'initialization' to slot [21] (header[kRngKey]).
4. ScienceNativeWorldRuntimeProjectionV1.founder_binding_v1 / apply_founders_to_state ignores 'founder'
   seed changes when all founders are homogeneous (and never passes founder seed to GPU RNG calls).
5. Compile-level check: science_request_v1_compiler.py allows continuation_state_ref with seeds={}.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    NATIVE_WORLD_CONTROL_FIELDS_V1,
    NATIVE_WORLD_SCHEMA_VERSION_V1,
    ScienceNativeWorldRuntimeProjectionV1,
    _runtime_row,
    _NativeWorldRuntimeRowV1,
    _sha256,
)


def make_control_row(seed_bindings: dict[str, int], *, world_id: str = "world-a") -> dict[str, object]:
    body = {
        "schema_version": NATIVE_WORLD_SCHEMA_VERSION_V1,
        "semantic_inputs_sha256": {"algorithm": "sha256", "hex": _sha256({"w": world_id})},
        "science_ownership_sha256": {"algorithm": "sha256", "hex": _sha256({"o": world_id})},
        "capability_mask_at_start": 127,
        "world": {"width": 32, "height": 32, "population": 256, "capacity": 512},
        "initialization": {
            "initial_population": 256,
            "initial_live_count": 256,
            "founder_profiles": ["native-neutral-v1"],
            "exact_founder_composition": [{"founder_profile_id": "native-neutral-v1", "count": 256}],
        },
        "seed_bindings": seed_bindings,
        "control_bindings": [],
        "time": {"authority": "absolute_tick_v1", "start_next_tick": 0, "total_ticks": 10},
    }
    return {**body, "control_digest": {"algorithm": "sha256", "hex": _sha256(body)}}


def main() -> None:
    base_seeds = {
        "ecology": 101,
        "founder": 202,
        "policy": 303,
        "mutation": 404,
        "task_environment": 505,
        "initialization": 606,
        "intervention": 707,
    }
    changed_intervention = {**base_seeds, "intervention": 999999999}
    empty_seeds: dict[str, int] = {}

    row_base = _NativeWorldRuntimeRowV1.from_dict(make_control_row(base_seeds, world_id="w0"))
    row_int = _NativeWorldRuntimeRowV1.from_dict(make_control_row(changed_intervention, world_id="w1"))
    row_empty = _NativeWorldRuntimeRowV1.from_dict(make_control_row(empty_seeds, world_id="w2"))

    r_base = list(_runtime_row(row_base, 0))
    r_int = list(_runtime_row(row_int, 0))
    r_empty = list(_runtime_row(row_empty, 0))

    # Check schema field names
    has_intervention = any("intervention" in f for f in NATIVE_WORLD_CONTROL_FIELDS_V1)
    # Check homogeneous founder shuffling invariance under founder seed change
    c_f1 = make_control_row(base_seeds, world_id="f1")
    c_f2 = make_control_row({**base_seeds, "founder": 888888888}, world_id="f2")
    proj1 = ScienceNativeWorldRuntimeProjectionV1.from_controls([c_f1])
    proj2 = ScienceNativeWorldRuntimeProjectionV1.from_controls([c_f2])
    b1 = proj1.founder_binding_v1()
    b2 = proj2.founder_binding_v1()

    # Check science_cuda_v2_carrier_v1 rejects empty seeds
    from eiel_composition.science_cuda_v2_carrier_v1 import (
        ScienceWorldBundleError,
    )
    # Check direct code inspection summary: continuation sets seeds={} in compiler
    compiler_src = (REPO / "eiel_composition" / "science_request_v1_compiler.py").read_text(encoding="utf-8")
    has_empty_cont_seeds = "if continuation_state_ref is not None" in compiler_src and "seeds = (\n            {}" in compiler_src

    # Check direct_sparse_runtime passes row[21] (initialization) as rng_keys
    # Check project_science_cuda_v2_native_control_v1 doc vs generic runtime
    out = {
        "control_fields": list(NATIVE_WORLD_CONTROL_FIELDS_V1),
        "intervention_field_present_in_native_row": has_intervention,
        "base_seed_slots_16_to_21": r_base[16:22],
        "changed_intervention_seed_slots_16_to_21": r_int[16:22],
        "native_rows_identical_when_only_intervention_seed_changes": r_base == r_int,
        "empty_seeds_silently_lowered_to_zeros": r_empty[16:22],
        "homogeneous_founders_same_assignment_digest_across_founder_seeds": (
            b1["ordered_founder_assignments_sha256"] == b2["ordered_founder_assignments_sha256"]
        ),
        "compiler_emits_empty_seeds_for_continuation": has_empty_cont_seeds,
        "note_carrier_rejects_empty_ecology": (
            "eiel_composition/science_cuda_v2_carrier_v1.py:1489-1494 rejects missing ecology seed on carrier path"
        ),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
