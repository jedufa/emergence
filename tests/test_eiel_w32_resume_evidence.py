"""Host-only checks of campaign authority over W32 dispatch and restore evidence."""
import json
from types import SimpleNamespace

import pytest

from engine.campaigns import cuda_full_evolution_v2_provider as provider
from engine.campaigns.canonical import canonical_sha256
from engine.campaigns.orchestration import (
    BatchExecutionContextV1,
    CampaignExecutionError,
)
from engine.campaigns.providers import CampaignProviderError
from engine.campaigns.science_cuda_v2_native_world_v1 import (
    native_world_control_set_sha256_v1,
    project_science_cuda_v2_native_world_v1,
)
from engine.campaigns.w32_execution_history_v1 import (
    carry_execution_history, verified_observations,
)
from engine.campaigns.w32_execution_proof_v1 import W32ExecutionProof, sink_receipt_id_v1
from engine.perf.cuda_full_evolution_v2 import direct_sparse_runtime as native
from engine.perf.cuda_full_evolution_v2.effective_execution_v1 import effective_execution_v1


UIDS = (100, 101)
CONTRACT = SimpleNamespace(B=2, profile_id="w32", start_next_tick=0, total_ticks=8, temporal_k=8)
LOADED = SimpleNamespace(
    artifact_sha256="b" * 64, manifest_sha256="a" * 64, device_identity={"index": 0}
)
DIGEST = {"algorithm": "sha256", "hex": "a" * 64}
SINK = provider.DIRECT_SPARSE_EVENT_SINK_ID_V3


def _input(index):
    profile = "native-forager-32-margin-32-v1"
    return {
        "semantic_inputs": {
            "world": {"world_profile_id": "generic-w32", "resident_capacity": 512,
                      "geometry": {"width": 32, "height": 32}},
            "initialization": {
                "initial_population": 4, "initial_live_count": 4,
                "exact_founder_composition": [{"founder_profile_id": profile, "count": 4}],
            },
            "dimension_bindings": {},
            "control_bindings": [
                {"control_id": "reproduction.energy_threshold", "resolved_value": 100,
                 "schedule": {"kind": "static"}, "descriptor_sha256": DIGEST},
                {"control_id": "selection.pressure", "resolved_value": 0,
                 "schedule": {"kind": "piecewise_constant_absolute_ticks",
                              "segments": [{"start_absolute_tick": 3, "value": 0.5},
                                           {"start_absolute_tick": 5, "value": 0.5}]},
                 "descriptor_sha256": DIGEST},
            ],
            "seed_bindings": dict(ecology=1, founder=2, policy=3, mutation=4 + index,
                                  task_environment=5, initialization=6),
            "time": {"authority": "absolute_tick_v1", "start_next_tick": 0,
                     "total_ticks": 8, "checkpoint_ticks": [5, 8]},
            "initial_state_identity": DIGEST,
        },
        "science": {"test_id": "w32", "test_version": "1", "study_id": "evidence",
                    "arm_id": "a", "replicate": index},
    }


def _proof(*, projected=True, seed=7):
    controls = tuple(project_science_cuda_v2_native_world_v1(_input(i)) for i in range(2))
    return W32ExecutionProof(
        contract=CONTRACT, world_uids=UIDS, seed=seed, capability_mask=127,
        native_control=None, controls=[obj.to_dict() for obj in controls] if projected else [],
        control_set_sha256=native_world_control_set_sha256_v1(controls) if projected else None,
        loaded=LOADED, sink_id=SINK,
    )


def _dispatch(proof, start, end, *, initialized=True, alter=None, founder="f"):
    projection = proof.projection
    rows = None if projection is None else [list(row) for row in projection.rows_at_tick(start)]
    if alter:
        alter(rows)
    value = effective_execution_v1(
        start_tick=start, end_tick=end, world_uids=UIDS,
        rng_keys=proof.keys, capability_mask=127, control_rows=rows,
        founder_states=([founder * 64] * 2, ["a" * 64, "b" * 64]) if initialized else None,
    )
    receipt = {**proof.expected, "effective_execution_v1": value}
    chain = proof.record(receipt, start=start, end=end)
    sample = f"dispatch-tick-{start:012d}-{end:012d}"
    body = {
        "schema_version": native.DIRECT_SPARSE_DURABLE_SINK_RECEIPT_SCHEMA_V3,
        "sample_id": sample, "sink_id": SINK, "world_uids": list(UIDS),
        "start_next_absolute_tick": start, "end_next_absolute_tick": end,
        "tick_count": end - start, "durable_content_sha256": "e" * 64,
        "dispatch_content_sha256": "c" * 64, "wire_abi": "direct_sparse_v3",
        "sink_receipt_id": sink_receipt_id_v1(sample, "e" * 64, chain),
        "artifact_sha256": LOADED.artifact_sha256, "manifest_sha256": LOADED.manifest_sha256,
    }
    digest = canonical_sha256(body)
    proof.sink = {**body, "receipt_sha256": digest}
    receipt.update(
        native_world_control=None if projection is None else {
            **proof.world_binding, "founder_application": projection.founder_binding_v1(),
        },
        tick_count=end - start, start_next_absolute_tick=start, end_next_absolute_tick=end,
        sink_receipt_sha256=digest, committed_next_absolute_tick=end,
        durable_envelope={"durable_content_sha256": "e" * 64},
        event_content_sha256="c" * 64, event_wire_abi="direct_sparse_v3",
        committed_world_ticks=2 * (end - start), enqueued_world_ticks=2 * (end - start),
        runtime_status="committed", event_status="exact_direct_sparse_content_sink_acknowledged",
    )
    return receipt


def _checkpoint(proof):
    tick = proof.history.frontier
    return SimpleNamespace(
        world_uids=UIDS, rng_keys=proof.keys, initial_next_absolute_tick=0,
        advanced_ticks=tick, acknowledged_event_next_tick=tick,
        last_sink_receipt_sha256=proof.sink["receipt_sha256"],
    )


@pytest.mark.parametrize("projected", [True, False])
def test_closed_loop_split_and_zero_dispatch_reuse(projected):
    first = _proof(projected=projected)
    _dispatch(first, 0, 3)
    checkpoint_5 = first.snapshot(_dispatch(first, 3, 5))
    assert checkpoint_5["committed_world_ticks"] == 10
    assert checkpoint_5["direct_sparse_execution_receipt"]["committed_world_ticks"] == 4
    second = _proof(projected=projected)
    second.restore(_checkpoint(first), checkpoint_5, current=5)
    checkpoint_8 = second.snapshot(_dispatch(second, 5, 8, initialized=False))
    assert checkpoint_8["committed_world_ticks"] == 16
    assert len(verified_observations(checkpoint_8)["effective_execution_segments_v1"]) == 2
    third = _proof(projected=projected)
    third.restore(_checkpoint(second), checkpoint_8, current=8)
    terminal = third.snapshot(None)
    assert terminal == checkpoint_8
    carry_execution_history(checkpoint_8, terminal)
    assert len(terminal["effective_execution_segments_v1"]) == 2
    with pytest.raises(CampaignProviderError, match="without a new dispatch"):
        third.snapshot(terminal["direct_sparse_execution_receipt"])


def test_delayed_checkpoint_settlement_never_sees_future_dispatch():
    owner = _proof()
    _dispatch(owner, 0, 3)
    frozen = owner.snapshot(_dispatch(owner, 3, 5))
    cp = _checkpoint(owner)
    final = owner.snapshot(_dispatch(owner, 5, 8))
    # No-op control transitions must respect the boundary even when the
    # compact representation shares the same effective row across it.
    assert len(frozen["effective_execution_segments_v1"][0][-1]["dispatches"]) == 1
    assert len(final["effective_execution_segments_v1"][0][-1]["dispatches"]) == 2
    _proof().restore(cp, frozen, current=5)
    _proof().restore(_checkpoint(owner), final, current=8)


@pytest.mark.parametrize("mode", ["boundary", "scheduled", "seed", "world_order"])
def test_well_formed_but_wrong_applied_schedule_fails_before_publication(mode):
    proof = _proof()
    if mode == "boundary":
        with pytest.raises(CampaignProviderError, match="crossed"):
            _dispatch(proof, 0, 4)
        return
    def alter(rows):
        if mode == "scheduled":
            rows[1][15] = 32768
        if mode == "seed":
            rows[0][16] += 1
        if mode == "world_order":
            rows.reverse()
    with pytest.raises(CampaignProviderError, match="requested schedule"):
        _dispatch(proof, 0, 3, alter=alter)


@pytest.mark.parametrize("field", [
    "artifact_sha256", "manifest_sha256", "device_identity", "committed_world_ticks",
    "sink_receipt_sha256", "runtime_status", "native_world_control", "event_status",
    "durable_envelope", "event_content_sha256", "event_wire_abi",
])
def test_receipt_must_match_restored_checkpoint(field):
    owner = _proof()
    value = owner.snapshot(_dispatch(owner, 0, 3))
    value["direct_sparse_execution_receipt"][field] = None
    with pytest.raises(CampaignProviderError, match="resume evidence rejected"):
        _proof().restore(_checkpoint(owner), value, current=3)


def test_no_missing_or_resealed_prefix_even_with_valid_internal_receipts():
    owner = _proof()
    prefix = owner.snapshot(_dispatch(owner, 0, 3))
    checkpoint = _checkpoint(owner)
    other = _proof()
    forged = other.snapshot(_dispatch(other, 0, 3, founder="d"))
    assert verified_observations(forged)
    # Copy the checkpoint's real sink to try to pass simple equality checks.
    forged["w32_last_sink_v1"] = prefix["w32_last_sink_v1"]
    forged["direct_sparse_execution_receipt"]["sink_receipt_sha256"] = (
        checkpoint.last_sink_receipt_sha256
    )
    with pytest.raises(CampaignProviderError, match="checkpoint sink"):
        _proof().restore(checkpoint, forged, current=3)
    with pytest.raises(CampaignProviderError, match="execution prefix"):
        _proof().restore(checkpoint, None, current=3)
    scalar = _proof(projected=False, seed=8)
    scalar_result = scalar.snapshot(_dispatch(scalar, 0, 3))
    with pytest.raises(CampaignProviderError, match="tick or owners"):
        _proof(projected=False, seed=9).restore(_checkpoint(scalar), scalar_result, current=3)

def test_checkpoint_and_resume_evidence_share_one_durable_frontier(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"status":"running"}', encoding="ascii")
    context = BatchExecutionContextV1(tmp_path, tmp_path, path)
    proof = _proof()
    prior = proof.snapshot(_dispatch(proof, 0, 3))
    checkpoint = {"time_authority": "absolute_tick_v1", "next_absolute_tick": 3}
    context.record_checkpoint(checkpoint, resume_evidence=prior)
    durable = json.loads(path.read_bytes())
    # Simulate the worker exiting before it can return a batch result.
    assert "result" not in durable
    restored = BatchExecutionContextV1(
        tmp_path, tmp_path, path, previous_batch_result=durable["resume_evidence"],
    )
    _proof().restore(_checkpoint(proof), restored.previous_batch_result, current=3)
    with pytest.raises(CampaignExecutionError, match="frontier"):
        context.record_checkpoint(dict(checkpoint, next_absolute_tick=4), resume_evidence=prior)
    assert json.loads(path.read_bytes()) == durable


def test_compiled_semantic_world_order_cannot_disagree_with_resident_order():
    cells = []
    controls = []
    for i in range(2):
        payload = _input(i)
        native_control = project_science_cuda_v2_native_world_v1(payload)
        controls.append(native_control)
        cells.append({
            "cell_id": str(i), "science_semantic_inputs": payload["semantic_inputs"],
            "science_ownership": payload["science"], "native_world_control": native_control.to_dict(),
        })
    digest = {"algorithm": "sha256", "hex": native_world_control_set_sha256_v1(controls)}
    binding = {"native_world_control_set_sha256": digest}
    plan = {
        "cells": cells, "execution": binding, "physical_batches": [dict(binding, cell_ids=["0", "1"])],
        "science_materialization": dict(
            binding, ordered_native_world_control_digests=[c.control_digest for c in controls],
        ),
    }
    assert provider._science_native_world_controls_v1(plan) == tuple(c.to_dict() for c in controls)
    plan["physical_batches"][0]["cell_ids"].reverse()
    with pytest.raises(CampaignProviderError, match="execution boundary"):
        provider._science_native_world_controls_v1(plan)


@pytest.mark.parametrize("word", [-1, 0.0, False, "3", 1 << 63])
def test_provider_never_coerces_invalid_seed_word(word):
    request = SimpleNamespace(
        cell_ids=("a", "b"), native_world_controls=(), native_rng_world_uids=(),
        seed_arrays=(("ecology", (word, word)), ("task", UIDS)),
    )
    with pytest.raises(CampaignProviderError, match="signed int64"):
        provider._seed_and_world_uids_v1(request)



@pytest.mark.parametrize("slots", [0, 1, 2])
def test_provider_terminal_restore_without_dispatch(monkeypatch, tmp_path, slots):
    """Drive the real provider settlement with a CPU double for the loaded CUDA owner."""
    source = _proof(projected=False)
    dispatch_receipt = _dispatch(source, 0, 8)
    history = source.snapshot(dispatch_receipt)
    restored = _checkpoint(source)
    restored.contract = CONTRACT
    artifact = {
        "selection": {"device_identity": LOADED.device_identity,
                      "selection": {"initial_capacity_rows_per_world": 4}},
        "binary_path": "unused", "binary_sha256": LOADED.artifact_sha256,
        "manifest_sha256": LOADED.manifest_sha256,
        "science_continuation_contract": {
            "contract_sha256": "d" * 64, "required_checkpoint_adapter_capability": "none",
            "required_canonical_identity_types": [],
        },
    }
    closed = []
    owner = SimpleNamespace(
        execution_receipt_v3=lambda: None, close=lambda: closed.append(True), counters=lambda: {},
    )
    instance = SimpleNamespace(
        readiness_reasons=lambda plan, request: [], _checkpoint_occurrence_adapter=object(),
        _artifact_validator=None, _artifact_loader=lambda *args, **kwargs: LOADED,
        _direct_sparse_owner_restorer=lambda *args, **kwargs: owner,
    )
    request = SimpleNamespace(
        native_world_controls=(), native_control=None, batch_id="first",
        cell_ids=("a", "b"), native_rng_world_uids=(), native_streamed_checkpoint=True,
        seed_arrays=(("ecology", (7, 7)), ("task", UIDS)),
        parameter_arrays=(
            ("cuda_native.execution_mode", ("eager", "eager")),
            ("cuda_native.event_transport", ("direct_sparse_v3", "direct_sparse_v3")),
            ("cuda_native.science_observation_mode", ("OFF", "OFF")),
        ),
        checkpoint_ticks=(8,), deliberate_restore_ticks=(8,), acs_checkpoint_slots=slots,
        total_ticks=8, payload=lambda: {"batch_id": "first"},
    )
    monkeypatch.setattr(provider, "_artifact_unit_v1", lambda *args, **kwargs: artifact)
    monkeypatch.setattr(provider, "_native_contract_v1", lambda *args: CONTRACT)
    monkeypatch.setattr(provider, "_restore_checkpoint_bundle_v1", lambda *args, **kwargs: restored)
    prefix = _interrupted_owner_attempt(
        monkeypatch, tmp_path, instance, request, source, dispatch_receipt,
    )
    assert verified_observations(prefix["result"]) == verified_observations(history)
    context = BatchExecutionContextV1(
        tmp_path, tmp_path / "batches" / "first", tmp_path / "manifest.json",
        previous_batch_result=prefix["result"],
    )
    result = provider._execute_native_batch_v1(
        provider=instance, plan={}, request=request, context=context,
        resume_checkpoint=prefix["checkpoint"],
    )
    assert result["status"] == "completed" and closed == [True]
    final = result["result"]
    assert final["event_dispatch_receipts"] == []
    assert final["committed_world_ticks"] == 16
    assert verified_observations(final) == verified_observations(history)
    assert final["direct_sparse_execution_receipt"] == history["direct_sparse_execution_receipt"]


def _interrupted_owner_attempt(monkeypatch, root, instance, request, source, receipt):
    from engine.campaigns import acs_native_detached_slots_v1 as detached
    from engine.campaigns import cuda_full_evolution_v2_acs_adapter as adapter

    path = root / "manifest.json"
    path.write_text('{"status":"running"}', encoding="ascii")
    context = BatchExecutionContextV1(root, root / "batches" / "first", path)
    calls = []

    def advance(ticks):
        assert ticks == 8
        calls.append("dispatch")
        return SimpleNamespace(start_next_absolute_tick=0, end_next_absolute_tick=ticks)

    def publish(*args, execution_chain, **kwargs):
        assert source.chain == execution_chain
        return {"path": "unused", "durable_envelope_path": "unused", "_w32_last_sink": source.sink}

    def last():
        assert "close" not in calls
        return receipt

    instance._acs_require_native_pool = False
    instance._direct_sparse_owner_initializer = lambda *a, **k: SimpleNamespace(
        advance_and_drain_v3=advance, execution_receipt_v3=last, close=lambda: calls.append("close"),
        checkpoint=lambda: object(), checkpoint_capture_source_v1=lambda: object(),
    )
    checkpoint = dict(path=str(root / "cp"), checkpoint_id="test", canonical_state_sha256="b" * 64)
    with monkeypatch.context() as patch:
        patch.setattr(BatchExecutionContextV1, "record_artifact", lambda *a, **k: None)
        patch.setattr(provider, "_persist_direct_sparse_event_dispatch_v3", publish)
        patch.setattr(provider, "_publish_checkpoint_bundle_v1",
                      lambda *a, **k: (root / "cp", "test", DIGEST, "b" * 64))
        patch.setattr(provider, "_seal_published_checkpoint_bundle_v1", lambda *a, **k: DIGEST)
        patch.setattr(provider, "_materialize_authoritative_occurrence_v1",
                      lambda *a, **k: (DIGEST, root / "occurrence"))
        patch.setattr(adapter, "CudaFullEvolutionV2CapturePoolV1", lambda **k: object())
        patch.setattr(adapter, "capture_native_resident_checkpoint_to_file_v1", lambda *a, **k: None)
        patch.setattr(detached, "ACSNativeDetachedSlotsV1", lambda slots: SimpleNamespace(
            slots=slots, begin_capture=lambda **k: 1, submit_capture=lambda *a: None,
            result=lambda *a, **k: checkpoint, acknowledge_durable=lambda token: None,
            close=lambda: None, telemetry=lambda: {"closed": True},
        ))
        prefix = provider._execute_native_batch_v1(
            provider=instance, plan={}, request=request, context=context, resume_checkpoint=None,
        )
    assert calls == ["dispatch", "close"] and prefix["status"] == "interrupted"
    stored = json.loads(path.read_bytes())
    assert stored["checkpoint"] == prefix["checkpoint"]
    assert verified_observations(stored["resume_evidence"]) == verified_observations(prefix["result"])
    return prefix


def test_sparse_publication_authenticates_the_actual_owner_receipt(monkeypatch, tmp_path):
    """Use the V3 file, receipt and owner protocol. Only the device frontier is substituted."""
    from engine.perf.cuda_full_evolution_v2 import runtime

    proof = _proof(projected=False)
    initial = _dispatch(proof, 0, 1)
    raw = dict(
        packed_events=b"", world_offsets=(0, 0, 0), event_counts=(0, 0),
        final_next_agent_ids=(257, 257), world_uids=UIDS, start_next_absolute_tick=0,
        end_next_absolute_tick=1, tick_count=1, artifact_sha256=LOADED.artifact_sha256,
        manifest_sha256=LOADED.manifest_sha256,
    )
    dispatch = runtime.CudaFullEvolutionSparseEventDispatchV3(
        **raw, drain_elapsed_seconds=0.0, count_projection_elapsed_seconds=0.0,
        compaction_and_transfer_elapsed_seconds=0.0, content_hash_elapsed_seconds=0.0,
        content_sha256=runtime._sparse_event_content_sha256(**raw),
    )
    initial.update(event_content_sha256=dispatch.content_sha256, event_wire_abi=dispatch.wire_abi)
    owner = object.__new__(native.CudaFullEvolutionDirectSparseOwnerV3)
    owner.contract = CONTRACT
    pending = native._PendingDirectSparseDispatchV3(
        start_next_absolute_tick=0, tick_count=1, dispatch=dispatch,
        dispatch_authority=native._capture_direct_sparse_dispatch_authority_v3(dispatch),
    )
    for name, value in {
        "closed": False, "poisoned_reason": None, "pending": pending,
        "pending_prepared_envelope": None, "advanced_ticks": 0, "last_execution_receipt": initial,
        "initial_next_absolute_tick": 0, "last_sink_receipt_sha256": None,
    }.items():
        setattr(owner, f"_CudaFullEvolutionDirectSparseOwnerV3__{name}", value)
    monkeypatch.setattr(owner, "_validate_frontier", lambda **kwargs: None)
    publication = provider._persist_direct_sparse_event_dispatch_v3(
        owner, dispatch, scratch_root=tmp_path, execution_chain=proof.chain,
    )
    proof.sink = publication["_w32_last_sink"]
    assert owner.committed_next_absolute_tick == 1
    assert proof.sink["receipt_sha256"] == owner._CudaFullEvolutionDirectSparseOwnerV3__last_sink_receipt_sha256
    result = proof.snapshot(owner.execution_receipt_v3())
    _proof(projected=False).restore(_checkpoint(proof), result, current=1)
