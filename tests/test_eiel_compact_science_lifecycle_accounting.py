"""Actual native output paths, scanned both at attempt and outer campaign scope."""
from types import SimpleNamespace

import pytest

from engine.campaigns import artifact_lifecycle as lifecycle


@pytest.mark.parametrize('prefix', ['', 'batches/batch-0000/attempt-0001/'])
def test_guard_counts_all_compact_files_and_keeps_replay_material_protected(tmp_path, prefix):
    root = tmp_path / 'run'
    batch = 'batches/batch-1/'
    compact = batch + 'science-compact/'
    dispatch = compact + 'dispatches/ticks-000000000000-000000000032/'
    snapshot = compact + 'snapshots/tick-000000000032/'
    checkpoints = batch + 'checkpoints/checkpoint-tick-000000000032/'
    frontier = compact + 'checkpoint-frontiers/tick-000000000032/'
    durable = [
        dispatch + 'event_agent_metrics_i64le.bin.gz', dispatch + 'sparse_lifecycle_events_v3.bin.gz',
        dispatch + 'birth_provenance_packed_u4.bin.gz', dispatch + 'manifest.json',
        snapshot + 'snapshot.jsonl.gz', snapshot + 'manifest.json', compact + 'capture-index-terminal.json',
        'science_observations_v1/batch-1/records-terminal.json',
        'reducer-artifacts/hereditary-attribution/birth-parent-child-records.bin.gz',
        'reducer-artifacts/hereditary-attribution/birth-parent-child-records-worker-2.bin.gz',
        'reducer-artifacts/hereditary-attribution/birth-parent-child-records-native-world-0001.bin.gz',
        'reducer-artifacts/compact_world_atlas_result.json',
        'reducer-artifacts/strategy_attribution_result.json', 'campaign_atlas_result.json',
    ]
    replay = [
        sub + name for sub, names in [
            (checkpoints, ['canonical_state.bin', 'metadata.json', 'bundle_complete.json']),
            (frontier, ['active_agent_metrics_i64le.gz', 'manifest.json']),
        ] for name in names
    ]
    for relative in durable + replay:
        path = root / prefix / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'123')
    contract = lifecycle.lifecycle_profile_contract_v1(lifecycle.SCIENCE_COMPACT)
    guard = lifecycle.RunStorageGuard(contract, run_root=root, reservation_root=tmp_path / 'reservations')
    status = guard.snapshot(include_reservations=False)
    assert status['bytes_by_zone'] == {
        'scratch': 0, 'durable': 3 * len(durable), 'checkpoints': 3 * len(replay), 'unknown': 0,
    }
    manifest = lifecycle.build_artifact_disposition_manifest_v1(
        {'artifact_lifecycle': contract}, run_root=root, terminal_status='completed',
        live_reference_status='none', audit_hold_status='released', replacement_verified=True,
    )
    assert manifest['summary']['unresolved_rx_bytes'] == 0
    protected = {row['path'] for row in manifest['artifacts']
                 if row['retention_class'] == 'R4' and not row['release_eligible']}
    assert protected == {prefix + rel for rel in replay}
    (root / prefix / snapshot / 'unreviewed.bin').write_bytes(b'xyz')
    (root / prefix / frontier / 'unexpected.bin').write_bytes(b'!')
    status = guard.snapshot(include_reservations=False)
    assert status['bytes_by_zone']['unknown'] == 3
    assert sum(status['bytes_by_zone'].values()) == status['total_run_bytes']
    manifest = lifecycle.build_artifact_disposition_manifest_v1({'artifact_lifecycle': contract}, run_root=root)
    assert manifest['summary']['unresolved_rx_bytes'] == 4


def test_progressive_and_total_estimates_include_gzip_and_manifest():
    from engine.campaigns import cuda_full_evolution_v2_provider as provider
    from engine.native_runtime.cuda_v2_compact_science_capture_v1 import compact_frontier_storage_bounds_v1
    contract = SimpleNamespace(B=3, temporal_k=64, total_ticks=1024)
    estimate = provider._direct_sparse_resource_estimate_v3(
        contract, checkpoint_boundaries=4, compact_science_capture=True, progressive_storage_guard=True,
        sealed_selection={
            'selected_batch_size': 3, 'temporal_k': 64, 'horizon_dependent_resident_bytes': 0,
            'initial_capacity_rows_per_world': 256, 'required_bytes': 3000,
            'event_transport': provider.DIRECT_SPARSE_EVENT_TRANSPORT_V3,
        },
        device_selection={'capacity_basis': {'total_vram_bytes': 50000, 'fixed_reserve_bytes': 100}},
    )
    bound = sum(compact_frontier_storage_bounds_v1(3))
    assert bound > 3 * 512 * 21 * 8
    assert estimate['compact_science_checkpoint_frontier_bytes_upper_bound'] == 4 * bound
    assert estimate['storage_reservation_boundary_increment_bytes_upper_bound'] == estimate['checkpoint_bytes_per_boundary_upper_bound'] + bound
    assert estimate['storage_reservation_emergency_checkpoint_bytes_upper_bound'] == estimate['checkpoint_bytes_per_boundary_upper_bound'] + bound
