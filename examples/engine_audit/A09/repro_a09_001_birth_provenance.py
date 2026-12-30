"""Repro A09-001: expand_packed_birth_provenance_v1 rejects valid odd-locus mutations.

Demonstrates a direct mismatch between the production birth provenance packer
(_compact_dispatch_payloads_v1 in engine/native_runtime/cuda_v2_compact_science_capture_v1.py)
and the replay expander (expand_packed_birth_provenance_v1 in
eiel_composition/exact_natural_source_state_recovery_v1.py).
"""

from __future__ import annotations

import hashlib
import json
import struct
import numpy as np

from eiel_composition.exact_natural_source_state_recovery_v1 import (
    ExactNaturalSourceStateRecoveryError,
    expand_packed_birth_provenance_v1,
    reconstruct_exact_natural_birth_v1,
)
from emergence_contracts.science_compact_capture import (
    COMPACT_SCIENCE_AGENT_METRIC_FIELDS_V1,
    COMPACT_SCIENCE_BIRTH_PROVENANCE_ENCODING_V1,
    COMPACT_SCIENCE_BIRTH_PROVENANCE_WIDTH_V1,
)
from engine.native_runtime.cuda_v2_compact_science_capture_v1 import (
    FROZEN_COMPACT_SCIENCE_DISPATCH_HOST_SCHEMA_V1,
    FrozenCompactScienceDispatchHostV1,
    _compact_dispatch_payloads_v1,
)


def make_parent(policy_val: int, trait_val: int) -> dict[str, list[int]]:
    return {
        "policy": [policy_val] * 224,
        "trait": [trait_val] * 32,
    }


def main() -> None:
    parent_a = make_parent(0, 0)
    parent_b = make_parent(0, 0)
    metric_width = len(COMPACT_SCIENCE_AGENT_METRIC_FIELDS_V1)
    results: dict[str, object] = {}

    for label, mutated_locus in [
        ("even_locus_0", 0),
        ("odd_locus_1", 1),
        ("odd_trait_locus_113", 113),
    ]:
        # Build unpacked 132-byte birth provenance matching native CUDA output:
        # mutation code 1 (+mutation_step) on allele 0 of mutated_locus (valid 4-bit code < 0x10).
        provenance = np.zeros((1, COMPACT_SCIENCE_BIRTH_PROVENANCE_WIDTH_V1), dtype=np.uint8)
        provenance[0, mutated_locus] = 0x01
        raw_event = struct.pack("<QQQQ", 10, 1, 2, 2 << 6)  # event_kind == 2 (birth)
        metrics_zero = np.zeros((1, metric_width), dtype="<i8").tobytes(order="C")

        frozen = FrozenCompactScienceDispatchHostV1(
            schema_version=FROZEN_COMPACT_SCIENCE_DISPATCH_HOST_SCHEMA_V1,
            packed_events=raw_event,
            event_agent_metrics_i64le=metrics_zero,
            event_birth_provenance_u8=provenance.tobytes(order="C"),
            metric_fields=COMPACT_SCIENCE_AGENT_METRIC_FIELDS_V1,
            birth_provenance_encoding=COMPACT_SCIENCE_BIRTH_PROVENANCE_ENCODING_V1,
            start_next_absolute_tick=0,
            end_next_absolute_tick=1,
            tick_count=1,
            event_wire_abi="test",
            event_count=1,
            event_content_sha256=hashlib.sha256(raw_event).hexdigest(),
            world_uids=(1,),
            world_offsets=(0, 1),
            logical_worlds_json=b"[]",
            native_world_control_set_sha256="0" * 64,
        )
        _packed_deaths, packed_bytes, n_deaths, n_births = _compact_dispatch_payloads_v1(frozen)
        assert n_deaths == 0 and n_births == 1 and len(packed_bytes) == 68

        entry: dict[str, object] = {
            "mutated_linked_locus": mutated_locus,
            "packed_byte_index": mutated_locus // 2,
            "packed_byte_hex": f"0x{packed_bytes[mutated_locus // 2]:02x}",
            "produced_by_production_packer": True,
        }
        try:
            expanded = expand_packed_birth_provenance_v1(packed_bytes)
            replayed = reconstruct_exact_natural_birth_v1(
                parent_a=parent_a,
                parent_b=parent_b,
                packed_birth_provenance=packed_bytes,
                mutation_step=1,
            )
            entry["expand_status"] = "OK"
            entry["roundtrip_exact"] = (expanded == provenance.tobytes(order="C"))
            entry["child_genome_state_id"] = replayed["child_genome_state_id"]
            entry["mutation_origin_count"] = replayed["mutation_origin_count"]
        except ExactNaturalSourceStateRecoveryError as exc:
            entry["expand_status"] = "ERROR"
            entry["error"] = str(exc)
        results[label] = entry

    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
