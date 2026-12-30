"""Top-level science ownership and report-only terminal cleanup.

Nested science consumers keep using the composition API. The public operator
CLI owns one fresh bundle, so its materializations cannot be shared by another
run and can be retired together after reduction and aggregation.
"""
from __future__ import annotations

from engine.runtime_roots import public_runtime_path

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from typing import Any, Callable, Mapping

from engine.campaigns.artifact_lifecycle import (
    ArtifactLifecycleError, _atomic_json, validate_artifact_disposition_manifest_v1,
)
from engine.campaigns.canonical import canonical_sha256
from engine.campaigns.report_only_closeout import closeout_report_only_run_v1, _write, _read_regular_json

REPORT_ROOT = Path(public_runtime_path('run-reports'))
OWNER_ROOT = Path(public_runtime_path('science-request-v1/report-only-runs'))
PENDING_ROOT = Path(public_runtime_path('lifecycle/pending'))
MAX_REPORT_BYTES = 1024 * 1024


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'


def _block(value: Any, language: str = 'json') -> str:
    text = _json(value) if language == 'json' else str(value)
    fence = '`' * max(3, max((len(x) for x in __import__('re').findall(r'`+', text)), default=0) + 1)
    return f'{fence}{language}\n{text}\n{fence}\n'


def _read(
    path: Path, *, max_bytes: int = MAX_REPORT_BYTES, root: Path | None = None,
    expected_sha256: str | None = None,
) -> dict:
    exact = path.absolute()
    if (root is not None and root.absolute() not in exact.parents) or (
        exact.resolve() != exact or not exact.is_file()
    ):
        raise ArtifactLifecycleError(f'missing, linked, or out-of-scope report input: {path}')
    value, raw = _read_regular_json(exact, limit=max_bytes)
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ArtifactLifecycleError(f'report input binding differs: {path}')
    return value


def _source_context(repo: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True)
    versions = {}
    for name in ('numpy', 'torch', 'PyYAML'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    # Preserve changed source as a reproduction patch, never binary evidence.
    scopes = ('engine', 'eiel_composition', 'emergence_contracts', 'emergence_evidence', 'tools',
              'emergence_agentkit', 'emergence_lab', 'emergence_worldkit', '_runner', '_config',
              'examples/research/duet', 'experiments_shared', 'registries', 'governance',
              'pyproject.toml', 'setup.cfg', 'requirements*.txt')
    patch = git('diff', '--no-ext-diff', '--no-textconv', 'HEAD', '--', *scopes)
    if 'Binary files ' in patch or 'GIT binary patch' in patch:
        raise ArtifactLifecycleError('commit changed binary source inputs before execution')
    untracked = git('ls-files', '-z', '--others', '--exclude-standard', '--', *scopes)
    additions = {}
    for name in filter(None, untracked.split('\0')):
        path = repo / name
        if path.is_symlink() or path.stat().st_size > MAX_REPORT_BYTES:
            raise ArtifactLifecycleError(f'unreportable source input: {name}')
        additions[name] = path.read_text()
    value = {'commit': git('rev-parse', 'HEAD').strip(), 'python': platform.python_version(),
             'platform': platform.platform(), 'packages': versions, 'source_patch': patch,
             'additional_source_files': additions,
             'execution_source_scopes': scopes,
             'execution_source_state': 'clean' if not patch and not additions else 'inline_changes'}
    if len(_json(value).encode()) > MAX_REPORT_BYTES // 2:
        raise ArtifactLifecycleError('commit source changes before running: reproduction source exceeds report budget')
    return value


def _w32_execution_evidence(runtime: Path) -> str:
    """Keep ordered W32 execution evidence when batch manifests are retired."""
    from engine.campaigns.w32_execution_history_v1 import verified_observations

    evidence = {}
    for path in sorted(runtime.glob("**/batches/*/manifest.json")):
        batch = _read(path, root=runtime, max_bytes=64 * MAX_REPORT_BYTES)
        result = batch.get("result")
        if not isinstance(result, Mapping):
            continue
        try:
            observation = verified_observations(result)
        except (ValueError, KeyError, TypeError) as error:
            raise ArtifactLifecycleError(f"unverified W32 batch {path}: {error}") from error
        if observation is not None:
            evidence[str(path.relative_to(runtime))] = observation
            if len(_json(evidence).encode()) > MAX_REPORT_BYTES:
                raise ArtifactLifecycleError("retain run because W32 execution history exceeds report budget")
    if not evidence:
        return ""
    return (
        "\n## W32 execution observations\n\n"
        "Each binding applies to its listed dispatches in world order. Key counts "
        "use the first tick of each dispatch. Equal starting states or streams "
        "can identify matched conditions. Distinct counts alone do not prove "
        "independent replication. Null initial states indicate a restored segment.\n\n"
        + _block(evidence)
    )


def build_science_report_v1(*, owner: Path, request: Mapping[str, Any], result: Mapping[str, Any], source: Mapping[str, Any]) -> str:
    runtime = Path(str(result['runtime_root']))
    materialization = Path(str(result['materialization_root']))
    if (owner not in runtime.parents or owner not in materialization.parents
            or any(p != p.resolve() for p in (owner, runtime, materialization))):
        raise ArtifactLifecycleError('report-only bundle does not own exact science outputs')
    if result.get('status') != 'COMPLETED' or result.get('ok') is not True:
        raise ArtifactLifecycleError('unfinished science cannot be retired')
    lifecycle = result.get('lifecycle_closeout', {})
    if lifecycle.get('inventory_complete') is not True or lifecycle.get('terminal_status') != 'completed':
        raise ArtifactLifecycleError('science lifecycle is not sealed and complete')
    manifest_path = runtime / 'artifact_disposition_manifest.json'
    if lifecycle.get('artifact_disposition_manifest_path') != str(manifest_path):
        raise ArtifactLifecycleError('missing or misdirected science disposition')
    manifest = validate_artifact_disposition_manifest_v1(
        _read(manifest_path, max_bytes=64 * MAX_REPORT_BYTES, root=runtime)
    )
    if manifest['manifest_sha256'] != lifecycle.get('artifact_disposition_manifest_sha256'):
        raise ArtifactLifecycleError('science disposition changed after execution')
    aggregate = result.get('aggregate')
    results = result.get('host_observation_closeout')
    if aggregate is not None:
        reference = aggregate.get('result') if isinstance(aggregate, dict) else None
        if not isinstance(reference, dict) or not reference.get('file_sha256') or not reference.get('path'):
            raise ArtifactLifecycleError('completed science aggregate lacks its result binding')
        results = _read(
            Path(reference['path']), max_bytes=64 * MAX_REPORT_BYTES, root=runtime,
            expected_sha256=reference['file_sha256'],
        )
    if not isinstance(results, dict) or not results:
        raise ArtifactLifecycleError('completed science lacks aggregate or observation results')
    plan = _read(materialization / 'science_request_plan_receipt.json')
    resolved = {}
    for key in ('base_campaign_plan', 'science_context'):
        ref = plan.get('resolved_inputs', {}).get(key)
        if not isinstance(ref, dict):
            raise ArtifactLifecycleError(f'missing resolved reproduction input: {key}')
        if not ref.get('path') or not ref.get('file_sha256'):
            raise ArtifactLifecycleError(f'incomplete resolved reproduction binding: {key}')
        resolved[key] = _read(
            Path(ref['path']), root=materialization, expected_sha256=ref['file_sha256'],
        )
    input_files = {}
    # Small initial-condition banks are inputs, not output checkpoints. Keep the
    # exact author-authored values in the recipe when this request uses one.
    bank = request.get('exact_natural_source_state_bank')
    if isinstance(bank, dict) and isinstance(bank.get('path'), str):
        path = Path(bank['path'])
        if not bank.get('file_sha256'):
            raise ArtifactLifecycleError('initial-condition bank lacks digest')
        input_files[bank['path']] = _read(
            path, max_bytes=256 * 1024, expected_sha256=bank['file_sha256'],
        )
    if request.get('continuation'):
        raise ArtifactLifecycleError('historical-state run needs an authored regeneration report before cleanup')
    report = (
        "# Science run\n\n" + _block({
            "campaign_id": request.get("campaign_id"), "question": request.get("question", ""),
        }) + "\n"
        '## Inputs\n\nSave this complete authoring request as `request.json`.\n\n' + _block(dict(request)) +
        '\nInitial-condition input files (recreate these paths or rebind their path and digest):\n\n' + _block(input_files) +
        '\n## Settings\n\nSource, software, and hardware identity at launch:\n\n' + _block(dict(source)) +
        '\nResolved plan and observation context used by this execution:\n\n' + _block(resolved) +
        _w32_execution_evidence(runtime) +
        '\n## Results\n\nExecution and aggregation completed. These are the recorded aggregate results; '
        'mechanical completion alone is not a positive scientific conclusion.\n\n' + _block(results) +
        '\n## Limitations\n\nThis report does not guarantee retention of raw events, evidence packages or output checkpoints. '
        'No new Qualification or inheritance is claimed. Reproduction requires the recorded software and '
        'compatible hardware; bitwise equality is not promised across environments. Embedded historical paths '
        'are provenance labels, not retained output dependencies. Optional interesting checkpoints may be '
        'deleted at any time and are never required by this recipe.\n\n'
        '## Reproduction\n\n'
        f"1. Check out source commit `{source['commit']}` in an isolated checkout. Apply `source_patch` with `git apply` "
        'and recreate `additional_source_files` from the Settings block if present.\n'
        '2. Install the recorded Python/package versions and build the native route with that checkout’s canonical '
        'build procedure. Recreate initial-condition files from Inputs, preserving values and validating digests.\n'
        '3. Use the resolved base campaign plan and science context above to reconstruct the same machine authority '
        'through `eiel science activate-authority`; regenerate native binary bindings on the compatible machine. '
        'Do not reuse deleted output paths or optional checkpoint-cache paths as source inputs.\n'
        '4. Save the Inputs request as `request.json`, then run '
        f"`./tools/bin/eiel science run request.json --compact-reducer-workers {source.get('compact_reducer_workers', 4)} --human`. "
        'It creates a fresh run. Seeds, controls, dimensions, absolute ticks, observation schedules and reducer '
        'settings are in the request. Compare the Results metrics with the same interpretation limits.\n'
        '5. To keep a selected checkpoint on a rerun, explicitly select its absolute tick before execution and '
        'export a self-contained optional copy to `$EIEL_RUNTIME_ROOT/interesting-checkpoints`. This is not a dependency '
        'of this run or recipe.\n'
    )
    if len(report.encode()) > MAX_REPORT_BYTES - 16384:
        raise ArtifactLifecycleError('report exceeds bounded text budget; author a compact regeneration recipe')
    return report


def queue_report_cleanup_v1(*, report_path: Path, roots: list[Path], source_commit: str, run_id: str, pending_root: Path = PENDING_ROOT) -> Path:
    core = {'schema_version': 'eiel_report_only_cleanup_pointer_v1', 'run_id': run_id,
            'report_path': str(report_path.absolute()), 'roots': [str(p.absolute()) for p in roots], 'source_commit': source_commit}
    digest = canonical_sha256(core)
    return _atomic_json(pending_root / f'report-only-{digest}.json', {**core, 'pointer_sha256': digest})


def run_science_with_report_v1(request_path: Path, *, executor: Callable[..., dict], repo_root: Path,
                               resume_root: Path | None = None, reducer_recovery_source_root: Path | None = None,
                               compact_reducer_workers: int = 4, owner_parent: Path = OWNER_ROOT,
                               report_parent: Path = REPORT_ROOT, pending_root: Path = PENDING_ROOT) -> dict:
    """Public top-level run: isolated owned outputs, report, automatic cleanup."""
    request = _read(request_path)
    if resume_root is None:
        source = _source_context(repo_root)
        source['compact_reducer_workers'] = compact_reducer_workers
        owner_parent.mkdir(parents=True, exist_ok=True)
        owner = Path(tempfile.mkdtemp(prefix='run-', dir=owner_parent))
        _atomic_json(owner / 'report-owner.json', {
            'schema_version': 'eiel_report_only_run_owner_v1',
            'runtime_root': str(owner), 'source': source, 'request': request,
        })
    else:
        resume = resume_root.expanduser().resolve()
        owner = resume.parent.parent
        marker = owner / 'report-owner.json'
        if not marker.is_file():
            # Legacy continuations preserve their existing binding. The operator
            # owns report-only closeout through storage finish-run afterwards.
            result = executor(request_path, resume_root=resume_root,
                              reducer_recovery_source_root=reducer_recovery_source_root,
                              compact_reducer_workers=compact_reducer_workers)
            if result.get('status') == 'COMPLETED':
                return {**result, 'ok': False, 'status': 'CLEANUP_PENDING',
                        'cleanup_reason': 'Legacy run requires a self-contained report and storage finish-run.'}
            return result
        saved = _read(marker)
        if (saved.get('schema_version') != 'eiel_report_only_run_owner_v1'
                or saved.get('runtime_root') != str(owner) or resume.parent != owner / 'runs'
                or canonical_sha256(saved.get('request')) != canonical_sha256(request)):
            raise ArtifactLifecycleError('resumed report owner request differs')
        source = saved['source']
        current = {**_source_context(repo_root), 'compact_reducer_workers': compact_reducer_workers}
        if canonical_sha256(source) != canonical_sha256(current):
            raise ArtifactLifecycleError('resumed report source or worker settings differ')
    result = executor(request_path, repo_root=repo_root, materialization_parent=owner / 'materializations',
                      runtime_parent=owner / 'runs', resume_root=resume_root,
                      reducer_recovery_source_root=reducer_recovery_source_root,
                      compact_reducer_workers=compact_reducer_workers)
    if result.get('status') != 'COMPLETED' or result.get('ok') is not True:
        return result
    report_path = report_parent / f'{owner.name}.md'
    try:
        if (canonical_sha256(request) != canonical_sha256(_read(request_path))
                or canonical_sha256(source) != canonical_sha256({
                    **_source_context(repo_root), 'compact_reducer_workers': compact_reducer_workers
                })):
            raise ArtifactLifecycleError('request or execution source changed during run')
        report = build_science_report_v1(owner=owner, request=request, result=result, source=source)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if report_path.exists():
            if report_path.read_text() != report:
                raise ArtifactLifecycleError('existing report differs; resume pending cleanup through its queue')
        else:
            _write(report_path, report)
        # Bind the published body to the terminal inventory. A retry must
        # never pair a different report with the same successful execution.
        ready = {
            'schema_version': 'eiel_report_only_finalization_v1',
            'owner_sha256': canonical_sha256(_read(owner / 'report-owner.json')),
            'runtime_root': str(result['runtime_root']),
            'report_sha256': hashlib.sha256(report.encode()).hexdigest(),
            'manifest_sha256': result['lifecycle_closeout']['artifact_disposition_manifest_sha256'],
        }
        ready_path = owner / 'report-ready.json'
        if ready_path.exists():
            if _read(ready_path) != ready:
                raise ArtifactLifecycleError('published report or terminal inventory changed')
        else:
            _atomic_json(ready_path, ready)
        queue_report_cleanup_v1(report_path=report_path, roots=[owner], source_commit=source['commit'],
                                run_id=str(request['campaign_id']), pending_root=pending_root)
        closed = closeout_report_only_run_v1(report_path=report_path, report_markdown=report, roots=[owner],
                                            source_commit=source['commit'], run_id=str(request['campaign_id']), apply=True)
        # The worker consumes this pointer idempotently and removes obsolete
        # nested lifecycle pointers; the report is the sole permanent output.
        return {'ok': True, 'status': 'COMPLETED', 'campaign_id': request['campaign_id'],
                'report_path': str(report_path), 'cleanup': closed['cleanup'], 'execution_started': True}
    except (ArtifactLifecycleError, OSError, ValueError) as error:
        return {**result, 'ok': False, 'status': 'CLEANUP_PENDING', 'report_path': str(report_path),
                'cleanup_reason': str(error), 'science_execution_completed': True}
