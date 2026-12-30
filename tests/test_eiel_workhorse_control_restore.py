"""Workhorse controls must survive exact restore and split-dispatch recovery."""

import os
from types import SimpleNamespace

import pytest

from engine.perf.cuda_full_evolution_v2.workhorse import continuation, probe
from engine.perf.cuda_full_evolution_v2.workhorse.contract import (
    workhorse_backend_temporal_k_candidates_v2,
)
from engine.perf.cuda_full_evolution_v2.workhorse.native_loader import WORKHORSE_PREBUILT_ENV_V2
from engine.perf.cuda_full_evolution_v2.workhorse.scientific_control import (
    workhorse_scientific_control_contract_v1,
    workhorse_scientific_control_contract_v2,
)


def _control(version):
    kwargs = dict(
        effective_next_absolute_tick=0, resource_multiplier=0.5, mutation_rate=0.0,
    )
    if version == 1:
        return workhorse_scientific_control_contract_v1(**kwargs)
    return workhorse_scientific_control_contract_v2(**kwargs, effects_mask=7)


def test_live_prebuilt_binds_both_abis_and_every_source():
    from engine.perf.cuda_full_evolution_v2.workhorse import build, native_loader

    rows = [{"path": name} for name in build.BOUND_SOURCE_RELATIVE_PATHS_V2]
    native_loader._require_live_inventory_paths_v2(rows)
    for wrong in [rows[:-1], list(reversed(rows)), [rows[1], *rows[1:]]]:
        with pytest.raises(native_loader.FullEvolutionWorkhorseLoadError, match="inventory"):
            native_loader._require_live_inventory_paths_v2(wrong)
    for version in (1, 2):
        for entry in ("apply_science_controls", "science_controls_readback", "science_control_abi_version"):
            assert f"{entry}_v{version}" in native_loader.WORKHORSE_REQUIRED_EXPORTS_V2


@pytest.mark.parametrize("version", [1, 2])
def test_readback_uses_applied_abi_at_both_frontiers(version):
    expected = [0, 32768] if version == 1 else [0, 32768, 7]
    scratch = object()

    def readback(buffer):
        assert buffer is scratch
        return SimpleNamespace(
            detach=lambda: SimpleNamespace(
                cpu=lambda: SimpleNamespace(tolist=lambda: [[*expected, 1]])
            )
        )

    module = SimpleNamespace(**{f"science_controls_readback_v{version}": readback})
    control = _control(version)
    assert control["native_mapping"]["ordered_values"] == expected
    assert continuation._scientific_control_readback(module, scratch, control) == [[*expected, 1]]


@pytest.mark.parametrize("version", [1, 2])
def test_controlled_rollback_and_split_on_device(version):
    artifact = os.getenv(WORKHORSE_PREBUILT_ENV_V2)
    if not artifact:
        pytest.skip("requires a Workhorse revision 5 prebuilt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a physical CUDA device")
    loaded = probe._load(artifact, torch)
    module = loaded.module
    supported = workhorse_backend_temporal_k_candidates_v2(loaded.shape, loaded.backend.backend_id)
    ticks = 2 if 2 in supported else 1
    owner = probe._allocate_owner(torch, loaded, 1, ticks)
    probe._initialize_owner(
        loaded, owner, world_uid_base=801, start_tick=0, rng_key=111, fixture=False
    )
    control = _control(version)
    fields = control["native_mapping"]["ordered_values"]
    expected = [[*fields, 1]]
    apply = getattr(module, f"apply_science_controls_v{version}")
    apply(owner.state, owner.scratch, torch.tensor([fields], device="cuda"), 0)
    assert continuation._scientific_control_readback(module, owner.scratch, control) == expected
    before = probe._tensor_bytes(owner.state)
    try:
        probe._prepare_graph_if_needed(loaded, owner, ticks, 0)
        module.advance(*owner, ticks)
        ordinary, _, statuses, next_ticks = probe._drain_sparse_page_v3(
            owner, torch, start_tick=0, end_tick=ticks
        )
        assert statuses == (0,) and next_ticks == (ticks,)
        after = probe._tensor_bytes(owner.state)
        owner.scratch.zero_()
        probe._restore_owner_state_bytes_v3(owner, torch, before)
        assert continuation._scientific_control_readback(module, owner.scratch, control) == expected
        if ticks == 2:
            # Exercise the actual retry path independently of event density.
            recovered, segments, retries = probe._recover_sparse_overflow_v3(
                owner, torch, start_tick=0, temporal_k=2, disable_mask=0, snapshot_bytes=before
            )
            assert len(segments) == 2 and retries == 1
            assert recovered == ordinary
        else:
            module.advance(*owner, ticks)
        assert probe._tensor_bytes(owner.state) == after
        assert continuation._scientific_control_readback(module, owner.scratch, control) == expected
    finally:
        probe._release_graph(loaded)
    # Swapping or clearing scratch without an explicit restore must fail
    # before the first tick, even when the requested mutation rate is zero.
    stale_owner = probe._allocate_owner(torch, loaded, 1, ticks)
    stale_owner.state.copy_(owner.state)
    stale_owner.scratch.zero_()
    stale_owner.events.fill_(1)
    with pytest.raises(RuntimeError, match="guard status 8"):
        apply(stale_owner.state, stale_owner.scratch, torch.tensor([fields], device="cuda"), ticks)
    try:
        probe._prepare_graph_if_needed(loaded, stale_owner, ticks, 0)
        module.advance(*stale_owner, ticks)
        events, counts, statuses, frontiers = probe._drain_sparse_page_v3(
            stale_owner, torch, start_tick=ticks, end_tick=2 * ticks
        )
        assert statuses == (9,) and frontiers == (ticks,)
        assert counts == (0,) and events == [[]]
        probe._field(stale_owner.state, loaded.layout, "header", torch)[0, 4] = 0
        assert probe._tensor_bytes(stale_owner.state) == after
    finally:
        probe._release_graph(loaded)
    with pytest.raises(RuntimeError):
        module.restore_derived(owner.state[:0], owner.scratch[:0])
    with pytest.raises(RuntimeError, match="overlap"):
        module.restore_derived(owner.state, owner.state[:, :owner.scratch.size(1)])
    for word, stale in [(2, 1), (14, 4)]:
        damaged = owner.state.clone()
        probe._field(damaged, loaded.layout, "header", torch)[0, word] = stale
        with pytest.raises(RuntimeError):
            module.restore_derived(damaged, owner.scratch)


@pytest.mark.parametrize("name", ["environment.resource.multiplier", "environment.resource_multiplier"])
def test_workhorse_regular_founders_never_silently_discard_controls(name):
    from engine.campaigns import cuda_full_evolution_v2_workhorse_provider as provider

    rows = [
        {"control_id": name, "schedule": {"kind": "static"}, "resolved_value": 1.0},
        {"control_id": "mutation.rate", "schedule": {"kind": "static"}, "resolved_value": 0.125},
    ]
    plan = {
        "science_materialization": {"schema_version": "fixture-v1"},
        "cells": [{"native_world_control": {"control_bindings": rows}}],
    }

    def validate():
        provider._validate_science_founder_default_controls_v1(
            plan, checkpoint_ticks=(2, 6), acs_checkpoint_slots=2
        )

    validate()
    for control in ("environment.resource.multiplier", "environment.resource_multiplier"):
        rows.append(dict(rows[0], control_id=control))
        with pytest.raises(provider.CampaignProviderError, match="duplicates"):
            validate()
        rows.pop()
    for control in ("selection.pressure", "policy.random_ties.enabled", None, []):
        rows.append(dict(rows[0], control_id=control))
        with pytest.raises(provider.CampaignProviderError, match="unsupported"):
            validate()
        rows.pop()
    for coefficient in (True, 1.5, 0.8):
        rows[0]["resolved_value"] = coefficient
        with pytest.raises(provider.CampaignProviderError, match="native defaults"):
            validate()


def test_workhorse_counts_exclude_carrier_metadata_and_measure_key_use():
    import hashlib
    import struct

    from engine.perf.cuda_full_evolution_v2.workhorse.contract import SUPPORTED_WORKHORSE_SHAPES_V2
    from engine.perf.cuda_full_evolution_v2.workhorse.layout import workhorse_layout_v2

    layout = workhorse_layout_v2(SUPPORTED_WORKHORSE_SHAPES_V2[0])
    assert continuation._workhorse_tick_key(13, 31, 7) == 0x6A1248BD185F6A98

    def execute(words, *, frontier=0, active=True, high_patch=False):
        facts, rows = [], []
        for slot in range(3):
            state = bytearray(layout.state_bytes_per_world)
            uid = 31 + slot
            struct.pack_into("<6Q", state, 0, uid, frontier, 1025,
                             layout.shape.initial_population if active else 0, 0, frontier)
            struct.pack_into("<2Q", state, 13 * 8, 13, 5)
            if high_patch:
                # A base of two makes even a half multiplier integral.
                struct.pack_into(
                    f"<{layout.shape.sites}H", state, layout.field("patch_pending").offset,
                    *([64] * layout.shape.sites),
                )
            if slot == 2:
                state[layout.field("energy").offset] = 15
            digest = hashlib.sha256(state).hexdigest()
            rows.append({"world_uid": uid, "rng_key": 13, "state_sha256": digest})
            facts.append(continuation._frontier_facts(state, digest, layout=layout, words=words))
        binding = {"selected_worlds_in_physical_order": rows}
        result = continuation._effective_control_execution(
            facts=facts, binding=binding, words=words, tick=frontier
        )
        with pytest.raises(continuation.WorkhorseIndexedContinuationError, match="observation"):
            continuation._effective_control_execution(
                facts=list(reversed(facts)), binding=binding, words=words, tick=frontier
            )
        return result

    genesis = execute([0, 65536])
    assert genesis["effective_mutation_threshold_u16"] == 0
    assert genesis["effective_effects_mask"] == 6
    assert genesis["unique_initial_state_count"] == genesis["unique_founder_state_count"] == 2
    assert genesis["distinct_assigned_rng_key_count"] == 3
    assert genesis["distinct_executed_rng_key_count"] == 3
    assert execute([8192, 65536], frontier=7)["unique_founder_state_count"] is None
    for words, high_patch, count in [
        ([8192, 65536], False, 0),
        ([8192, 32768], False, 3),
        ([8192, 32768, 7], True, 0),
        ([8192, 32768, 1], False, 0),
    ]:
        extinct = execute(words, frontier=7, active=False, high_patch=high_patch)
        assert extinct["distinct_executed_rng_key_count"] == count
        assert extinct["unique_founder_state_count"] is None
