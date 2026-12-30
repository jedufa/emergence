from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from engine.campaigns import artifact_lifecycle as lifecycle, root_retirement
from eiel_composition import science_run_report as reporting


@pytest.fixture
def setup(tmp_path, monkeypatch):
    runtime = tmp_path / 'causyl-runtime'
    runtime.mkdir()
    monkeypatch.setattr(root_retirement, 'CANONICAL_RUNTIME_ROOTS', frozenset({runtime}))
    monkeypatch.setattr(root_retirement, '_assert_live_state_clear', lambda root: None)
    monkeypatch.setattr(reporting, '_source_context', lambda repo: {'commit': 'a' * 40, 'source_patch': '', 'additional_source_files': {}})
    request = tmp_path / 'request.json'
    request.write_text(json.dumps({'campaign_id': 'repeatable-test', 'question': 'Test', 'run': {'total_ticks': 10}}))
    return request, dict(repo_root=tmp_path, owner_parent=runtime / 'owned', report_parent=tmp_path / 'reports', pending_root=runtime / 'pending')


def executor(request, **options):
    run = options['runtime_parent'] / 'run'
    mat = options['materialization_parent'] / 'plan'
    run.mkdir(parents=True)
    mat.mkdir(parents=True)
    aggregate = run / 'aggregate.json'
    aggregate.write_text(json.dumps({
        'decision': 'VALID_NEGATIVE',
        'worlds': [{'recorded_energy': 42}],
        'strategy_attribution_result': {
            'world_results': [{'arm': 'other', 'n': i} for i in range(90)]
        },
        'world_results': [{'world_id': f'arm-a-{index}', 'measurements': [index]} for index in range(65)],
        'summary': {'surviving': 0},
    }))
    (run / 'checkpoint.bin').write_bytes(b'checkpoint')
    disposition = lifecycle.build_artifact_disposition_manifest_v1(
        {'campaign_id': 'repeatable-test', 'artifact_lifecycle':
            lifecycle.lifecycle_profile_contract_v1(lifecycle.SCIENCE_COMPACT)},
        run_root=run, terminal_status='completed', live_reference_status='none',
        audit_hold_status='released', qualification_hold_status='not_required',
        inventory_complete=True, artifact_inventory=[
            {'path': f.name, 'bytes': f.stat().st_size,
             'sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'retention_class': 'R1'}
            for f in sorted(run.iterdir())
        ],
    )
    manifest = run / 'artifact_disposition_manifest.json'
    manifest.write_text(json.dumps(disposition))
    resolved = {}
    for key in ('base_campaign_plan', 'science_context'):
        path = mat / f'{key}.json'
        path.write_text(json.dumps({'identity': key, 'settings': {'ticks': 10}}))
        resolved[key] = {'path': str(path), 'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (mat / 'science_request_plan_receipt.json').write_text(json.dumps({'resolved_inputs': resolved}))
    return {'ok': True, 'status': 'COMPLETED', 'runtime_root': str(run), 'materialization_root': str(mat),
            'lifecycle_closeout': {
                'inventory_complete': True, 'terminal_status': 'completed',
                'artifact_disposition_manifest_path': str(manifest),
                'artifact_disposition_manifest_sha256': disposition['manifest_sha256'],
            },
            'aggregate': {'result': {'path': str(aggregate), 'file_sha256': hashlib.sha256(aggregate.read_bytes()).hexdigest()}}}


def test_full_owner_cleanup_keeps_only_report_and_pending_pointer(setup):
    request, options = setup
    result = reporting.run_science_with_report_v1(request, executor=executor, **options)
    assert result['status'] == 'COMPLETED'
    assert list(options['owner_parent'].iterdir()) == []
    report = Path(result['report_path']).read_text()
    assert 'VALID_NEGATIVE' in report
    assert '"recorded_energy": 42' in report
    assert '"n": 89' in report
    assert '"arm-a-64"' in report
    assert 'total_ticks' in report
    assert 'Cleanup' in report
    assert len(list(options['pending_root'].glob('*.json'))) == 1
    assert [p.suffix for p in options['report_parent'].iterdir()] == ['.md']


def test_unfinished_run_not_deleted_or_reported_completed(setup):
    request, options = setup
    def waiting(request, **kwargs):
        value = executor(request, **kwargs)
        value.update(ok=False, status='WAIT_STORAGE')
        return value
    result = reporting.run_science_with_report_v1(request, executor=waiting, **options)
    assert result['status'] == 'WAIT_STORAGE'
    assert Path(result['runtime_root']).is_dir()
    assert not options['report_parent'].exists()


def test_failed_report_never_deletes_checkpoint(setup, monkeypatch):
    request, options = setup
    def cannot_report(**kwargs):
        raise ValueError('unavailable reproduction recipe')
    monkeypatch.setattr(reporting, 'build_science_report_v1', cannot_report)
    result = reporting.run_science_with_report_v1(request, executor=executor, **options)
    assert result['status'] == 'CLEANUP_PENDING'
    assert result['ok'] is False
    assert (Path(result['runtime_root']) / 'checkpoint.bin').is_file()


def test_live_owner_queues_cleanup_for_worker(setup, monkeypatch):
    request, options = setup
    def busy(root):
        raise root_retirement.RootRetirementError('live consumer')
    monkeypatch.setattr(root_retirement, '_assert_live_state_clear', busy)
    result = reporting.run_science_with_report_v1(request, executor=executor, **options)
    assert result['status'] == 'CLEANUP_PENDING'
    assert Path(result['report_path']).is_file()
    assert Path(result['runtime_root']).is_dir()
    assert len(list(options['pending_root'].glob('*.json'))) == 1


def test_separate_runs_have_separate_materializations(setup):
    request, options = setup
    seen = []
    def paused(request, **kwargs):
        seen.append(kwargs['materialization_parent'])
        return executor(request, **kwargs) | {'status': 'PAUSED', 'ok': False}
    for _ in range(2):
        reporting.run_science_with_report_v1(request, executor=paused, **options)
    assert len(set(seen)) == 2
    assert all(p.is_dir() for p in seen)


def test_missing_resolved_configuration_preserves_run(setup):
    request, options = setup
    def broken(request, **kwargs):
        result = executor(request, **kwargs)
        (Path(result['materialization_root']) / 'science_request_plan_receipt.json').write_text('{"resolved_inputs":{}}')
        return result
    result = reporting.run_science_with_report_v1(request, executor=broken, **options)
    assert result['status'] == 'CLEANUP_PENDING'
    assert 'missing resolved reproduction input' in result['cleanup_reason']
    assert Path(result['runtime_root']).exists()


def test_public_science_command_uses_report_owner(monkeypatch, tmp_path):
    from eiel_composition import science_instrument_cli as cli
    from eiel_composition import science_request_v1_front_door as front
    calls = []
    monkeypatch.setattr(front, 'validate_science_request_v1', lambda path: {'ok': True})
    def owned(path, **kwargs):
        calls.append((path, kwargs))
        return {'ok': True, 'status': 'COMPLETED', 'report_path': '/reports/run.md'}
    monkeypatch.setattr(reporting, 'run_science_with_report_v1', owned)
    (tmp_path / 'request.json').write_text('{"schema_version":"EIEL_SCIENCE_REQUEST_V1"}')
    assert cli.main(['run', str(tmp_path / 'request.json'), '--compact-reducer-workers', '2']) == 0
    assert len(calls) == 1
    assert calls[0][1]['compact_reducer_workers'] == 2


def test_invalid_cli_request_never_allocates_report_owner(monkeypatch, tmp_path):
    from eiel_composition import science_instrument_cli as cli
    from eiel_composition import science_request_v1_front_door as front
    monkeypatch.setattr(front, 'validate_science_request_v1', lambda path: {'ok': False, 'status': 'INVALID'})
    monkeypatch.setattr(reporting, 'run_science_with_report_v1', lambda *a, **kw: pytest.fail('owner allocated for invalid request'))
    assert cli.main(['run', str(tmp_path / 'request.json')]) == 2


@pytest.mark.parametrize('case', [
    'missing', 'wrong-root', 'incomplete', 'failed', 'bad-seal', 'audit', 'qualification',
    'live', 'rx', 'zero-rx', 'row-hold', 'retained', 'digest', 'extra-file', 'nested',
    'unauthorized', 'stale-receipt',
])
def test_owner_refuses_unsafe_retirement(setup, case):
    request, options = setup

    def unsafe(request, **kwargs):
        result = executor(request, **kwargs)
        run = Path(result['runtime_root'])
        path = run / 'artifact_disposition_manifest.json'
        manifest = json.loads(path.read_text())
        row = manifest['artifacts'][0]
        if case == 'missing':
            path.unlink()
            return result
        if case == 'wrong-root':
            manifest['runtime_root'] += '-sibling'
        if case == 'incomplete':
            manifest['inventory']['complete'] = False
        if case == 'failed':
            manifest['terminal_status'] = 'failed'
        if case == 'audit':
            manifest['retention']['audit_hold_status'] = 'active'
        if case == 'qualification':
            manifest['retention']['qualification_hold_status'] = 'active'
        if case == 'live':
            row['live_reference_status'] = 'active'
        if case == 'rx':
            manifest['summary']['unresolved_rx_bytes'] = 1
        if case == 'zero-rx':
            row.update(retention_class='RX', bytes=0, release_eligible=False)
        if case == 'row-hold':
            row['audit_hold_status'] = 'active'
        if case == 'retained':
            row.update(retention_class='R5', release_eligible=False)
        if case == 'digest':
            row['sha256'] = '0' * 64
        if case == 'extra-file':
            (run / 'unlisted').touch()
        if case == 'nested':
            nested = run.parent.parent / 'materializations' / 'nested'
            nested.mkdir()
            (nested / path.name).write_text('{}')
        if case == 'unauthorized':
            manifest['prune']['automatic_prune_allowed'] = False
        if case == 'stale-receipt':
            (run / 'storage_disposition_receipt.json').write_text('{}')
        del manifest['manifest_sha256']
        digest = lifecycle.canonical_sha256(manifest)
        manifest['manifest_sha256'] = 'f' * 64 if case == 'bad-seal' else digest
        path.write_text(json.dumps(manifest))
        result['lifecycle_closeout']['artifact_disposition_manifest_sha256'] = digest
        return result

    result = reporting.run_science_with_report_v1(request, executor=unsafe, **options)
    assert result['status'] == 'CLEANUP_PENDING'
    assert not result['ok']
    assert (Path(result['runtime_root']) / 'checkpoint.bin').read_bytes() == b'checkpoint'


@pytest.mark.parametrize('data', ['{"n":1, "n":2}', '{"n":NaN}', '{"n":1e999}'])
def test_noncanonical_result_is_never_silently_reinterpreted(tmp_path, data):
    path = tmp_path / 'result.json'
    path.write_text(data)
    with pytest.raises(reporting.ArtifactLifecycleError):
        reporting._read(path)


@pytest.mark.parametrize('held', [False, True])
def test_terminal_science_uses_real_passport_and_storage_receipt(setup, held):
    from eiel_composition.science_request_v1_front_door import _publish_science_lifecycle_closeout_v1
    request, options = setup

    def terminal(request, **kwargs):
        result = executor(request, **kwargs)
        run = Path(result['runtime_root'])
        (run / 'artifact_disposition_manifest.json').unlink()
        contract = lifecycle.lifecycle_profile_contract_v1(lifecycle.SCIENCE_COMPACT)
        if not held:
            contract.pop('contract_sha256', None)
            contract['retention']['audit_hold_binding'] = 'not_required'
            contract = lifecycle.validate_run_artifact_lifecycle_contract_v1(contract)
        plan = {'campaign_id': 'repeatable-test', 'plan_sha256': 'c' * 64, 'artifact_lifecycle': contract}
        (run / 'artifact_lifecycle_contract.json').write_text(json.dumps(contract))
        result['lifecycle_closeout'] = _publish_science_lifecycle_closeout_v1(
            root=run, plan=plan, source_identity={'request_sha256': 'b' * 64},
            provider_id='test', terminal_status='completed', inventory_complete=True,
            register_archive=False,
        )
        return result

    result = reporting.run_science_with_report_v1(request, executor=terminal, **options)
    if held:
        assert result['status'] == 'CLEANUP_PENDING'
        assert (Path(result['runtime_root']) / 'checkpoint.bin').exists()
        return
    assert result['status'] == 'COMPLETED', result.get('cleanup_reason')
    assert list(options['owner_parent'].iterdir()) == []
    assert 'arm-a-64' in Path(result['report_path']).read_text()


def test_resumed_report_rejects_source_drift(setup, monkeypatch):
    request, options = setup
    result = reporting.run_science_with_report_v1(
        request, executor=lambda *a, **k: executor(*a, **k) | {'status': 'PAUSED', 'ok': False},
        **options,
    )
    monkeypatch.setattr(reporting, '_source_context', lambda repo: {'commit': 'b' * 40})
    with pytest.raises(reporting.ArtifactLifecycleError, match='source or worker'):
        reporting.run_science_with_report_v1(
            request, executor=lambda *a, **k: pytest.fail('must not launch'),
            resume_root=Path(result['runtime_root']), **options,
        )


def test_required_hold_cannot_be_waived_by_resealing_manifest(setup):
    request, options = setup

    def missing_release(request, **kwargs):
        result = executor(request, **kwargs)
        path = Path(result["lifecycle_closeout"]["artifact_disposition_manifest_path"])
        manifest = json.loads(path.read_text())
        manifest["retention"]["audit_hold_status"] = "not_required"
        for row in manifest["artifacts"]:
            row["audit_hold_status"] = "not_required"
        del manifest["manifest_sha256"]
        manifest["manifest_sha256"] = lifecycle.canonical_sha256(manifest)
        path.write_text(json.dumps(manifest))
        result["lifecycle_closeout"]["artifact_disposition_manifest_sha256"] = manifest["manifest_sha256"]
        return result

    result = reporting.run_science_with_report_v1(request, executor=missing_release, **options)
    assert result["status"] == "CLEANUP_PENDING"
    assert (Path(result["runtime_root"]) / "checkpoint.bin").is_file()
