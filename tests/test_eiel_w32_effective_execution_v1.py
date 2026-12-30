"""Recompute bounded and quantized W32 laws independently of request labels."""

from copy import deepcopy
import hashlib

import pytest

from engine.perf.cuda_full_evolution_v2.direct_sparse_runtime import (
    effective_execution_v1, validate_effective_execution_v1,
)
from engine.perf.cuda_full_evolution_v2.effective_execution_v1 import (
    _digest, initial_states_v1,
)
from engine.perf.cuda_full_evolution_v2.layout import state_layout_v2


def _receipt():
    row = [7935, 2048, 1, 96, 63, 2, 3, 52429, 1, 4, 1, 24, 5, 100, 30, 0,
           7, 13, 23, 29, 31, 37]
    pressure = row.copy()
    pressure[15] = 16384
    mutation = row.copy()
    mutation[19] = 0
    return effective_execution_v1(
        start_tick=2, end_tick=4,
        world_uids=[11, 12, 13], rng_keys=[37] * 3, capability_mask=127,
        control_rows=[row, pressure, mutation],
        founder_states=(["a" * 64] * 3, ["b" * 64, "b" * 64, "c" * 64]),
    )


def test_nominal_pressure_floor_and_fractional_growth():
    applied = _receipt()
    assert validate_effective_execution_v1(
        applied, start_tick=2, end_tick=4, world_count=3
    ) == applied
    assert applied["ordered_profile_indices"] == [0, 1, 0]
    nominal, quarter = applied["effective_profiles"]
    assert nominal["effective_repro_threshold"] == 100
    assert quarter["effective_repro_threshold"] == 31
    assert nominal["effective_child_energy"] == 60
    assert nominal["effective_growth_base_q16"] == 104858
    assert nominal["effective_growth_floor"] == 1
    assert nominal["effective_growth_remainder_q16"] == 39322
    assert applied["unique_founder_state_count"] == 1
    assert applied["unique_initial_state_count"] == 2
    assert applied["distinct_stream_set_count"] == 2
    assert applied["distinct_executed_rng_key_count"] == 4
    assert applied["control_readback_bytes"] == 3 * 22 * 8


def test_scalar_and_checkpoint_without_initial_state():
    receipt = effective_execution_v1(
        start_tick=22, end_tick=24,
        world_uids=[11, 12], rng_keys=[0, 0], capability_mask=127,
    )
    assert receipt["unique_founder_state_count"] is None
    assert receipt["ordered_initial_state_sha256"] is None
    assert receipt["distinct_stream_set_count"] == 2
    assert receipt["distinct_executed_rng_key_count"] == 2
    assert receipt["effective_profiles"][0]["effective_child_energy"] == 60
    assert receipt["effective_profiles"][0]["effective_growth_base_q16"] == 65536
    assert validate_effective_execution_v1(
        receipt, start_tick=22, end_tick=24, world_count=2
    ) == receipt


@pytest.mark.parametrize("damage", ["profile", "index", "key_count", "founders", "owners",
                                     "tick", "bool", "mismatched_rows"])
def test_failed_recomputation_rejects_resealed_metadata(damage):
    bad = deepcopy(_receipt())
    if damage == "profile":
        bad["effective_profiles"][0]["effective_repro_threshold"] = 1
    elif damage == "index":
        bad["ordered_profile_indices"][0] = 9999
    elif damage == "key_count":
        bad["distinct_executed_rng_key_count"] = 1
    elif damage == "founders":
        bad["ordered_founder_state_sha256"][0] = "d" * 64
    elif damage == "owners":
        bad["ordered_seed_words"][1][4] += 1
    elif damage == "tick":
        bad["start_next_absolute_tick"] = 3
    elif damage == "bool":
        bad["unique_founder_state_count"] = True
    else:
        bad["ordered_seed_words"].pop()
    del bad["receipt_sha256"]
    bad["receipt_sha256"] = _digest(bad)
    with pytest.raises(ValueError):
        validate_effective_execution_v1(bad, world_count=3, start_tick=2, end_tick=4)


def test_device_initialization_fingerprint_scope_and_partial_chunk():
    torch = pytest.importorskip("torch")
    layout = state_layout_v2()
    state = torch.zeros((9, layout.state_bytes_per_world), dtype=torch.uint8)
    state[:, 0] = torch.arange(1, 10)
    state[1, 12 * 8] = 31
    state[2, layout.field("resource").offset_bytes] = 1
    state[3, layout.canonical_checkpoint_bytes_per_world] = 9
    state[8, layout.field("trait_alleles").offset_bytes + 1] = 1
    founders, physical = initial_states_v1(state)
    assert len(set(founders)) == 2 and len(set(physical)) == 3
    assert founders[0] == founders[1] == founders[2] == founders[3]
    assert physical[0] == physical[1] == physical[3] != physical[2]
    assert founders[0] == hashlib.sha256(bytes(191744 - 23744)).hexdigest()
    assert physical[0] == hashlib.sha256(bytes(191744 - 192)).hexdigest()
