"""One private CPU run per frozen Duet D4 request. See commands.md."""
import csv
import fcntl
import io
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace

from . import paired, run as r
from tools.assist import research as a
from tools.assist.research import require


SCHEMA = 'duet.d4.cpu.v1'
LAYOUTS = ('fixed', 'scattered', 'rotating', 'rotating_scattered')
REFERENCE = {
    'pilot': '581227aa02c2aed3bb563b8592191b110a01bc7f22d7554efef80893993296f8',
    'replication': '40e29b6a47a755b407843f65cb571e75e8d3c5f0cf41f733ba2fd30960db3889',
    'discovery': 'fd66b89a78b69a5512a60defbea526a2727d2984310fd14e821e9a2442f7b36f',
}
BLOCK_DIGEST = 'fc24a6aa563a82c8c648c9179f3b56cc2be203124060315c8a3a15180df84213'
BLOCKS = tuple(f'b{i:02}' for i in range(1, 17))
PAIR = ('combined', 'rotating_scattered')
OPTIONS = {'schema', 'cohort', 'experiment', 'origins', 'arms', 'layout', 'rate',
           'period', 'development_risk', 'challenge_risk', 'mode', 'autopilot'}


def digest(obj):
    return a.digest(a.encode(obj))


def selection(value, default, kind, label):
    require(isinstance(value, list) and value and all(type(x) is kind for x in value),
            'expected a nonempty '+label+' list')
    keys = set(value)
    require(len(keys) == len(value) and keys.issubset(default), 'unknown or repeated '+label)
    return [x for x in default if x in keys]


def public_plan(cohort):
    require(cohort in (*REFERENCE, *BLOCKS), 'use pilot, discovery, replication or a registered expansion block')
    directory = 'reservations' if cohort in REFERENCE else 'expansion'
    folder = r.HERE/directory/cohort
    spec = a.load(folder/'spec.json')
    manifest = a.verify(folder, spec)
    require(spec['name'] == 'd4-'+cohort, 'cohort name drift')
    if cohort in REFERENCE:
        require(manifest == REFERENCE[cohort], 'reference plan changed')
    else:
        inventory = b''.join((folder.parent/k/'manifest.json').read_bytes() for k in BLOCKS)
        require(a.digest(inventory) == BLOCK_DIGEST, 'expansion reservation drift')
        require(spec['founders'] == 128 and tuple(spec['arms']) == PAIR
                and spec['contrasts'] == [list(reversed(PAIR))], 'expansion plan changed')
    return spec


def custom_plan(name, registry, reserved):
    require(isinstance(name, str) and a.NAME.fullmatch(name) and registry is not None,
            'supply a reserved Assist experiment name and --registry')
    require(name not in {'d4-'+k for k in (*REFERENCE, *BLOCKS)},
            'reserved D4 name')
    root = registry.resolve()
    require(not root.is_relative_to(r.REPO), 'use a private Assist registry outside the checkout')
    path = root/name/'spec.json'
    spec = a.load(path)
    require(spec.get('name') == name and spec.get('backend') == 'cpu', 'expected named CPU reservation')
    prior = a.experiment(SimpleNamespace(spec=path, registry=root, reserved=reserved, verify=True))
    require(a.verify(root/name, spec) == prior['manifest_sha256'], 'registry changed')
    seeds, fields, _ = a.design(spec)
    keys = set(seeds) | set(fields)
    # Include held-out founders and field IDs even when no outcomes exist.
    for cohort in (*REFERENCE, *BLOCKS):
        known = public_plan(cohort)
        s, f, _ = a.design(known)
        require(keys.isdisjoint(s) and keys.isdisjoint(f), 'reserved D4 founder or field')
    a.check_public(keys)  # fixed offline schedules and indexed tables, no provider
    return spec


def plan(request, registry=None, reserved=None, *, snapshot=None):
    """Compile exactly one verified plan. A snapshot is only for local evidence reads."""
    require(isinstance(request, dict) and request.keys() <= OPTIONS
            and request.get('schema') == SCHEMA, 'invalid D4 v1 request')
    require(('cohort' in request) != ('experiment' in request), 'use either cohort or experiment')
    cohort = request.get('cohort')
    if 'cohort' in request:
        require(registry is None and isinstance(cohort, str), 'cohorts use repository reservations')
        spec = public_plan(cohort)
    elif snapshot is None:
        spec = custom_plan(request['experiment'], registry, reserved)
    else:
        spec = snapshot
        require(spec['name'] == request['experiment'], 'reservation mismatch')
    seeds, fields, arms = a.design(spec)
    require(spec['backend'] == 'cpu' and set(arms) <= {*r.ARMS, PAIR[1]}
            and set(seeds).isdisjoint(fields)
            and (spec.get('prefix', 57600), spec.get('ticks', 14400)) == (57600, 14400),
            'need D4 CPU arms, separate field keys and phases of 57600 + 14400 ticks')
    replay = cohort in REFERENCE
    if not replay:
        require(not {'origins', 'arms'}.intersection(request), 'preserve the complete reservation')
    selected = selection(request.get('origins', list(seeds)), seeds, int, 'origin')
    labels = selection(request.get('arms', list(arms)), arms, str, 'arm')
    mode, layout = request.get('mode', 'main'), request.get('layout', 'fixed')
    require(mode in ('main', 'alt') and layout in LAYOUTS, 'unknown build or layout')
    geometry = LAYOUTS.index(layout)
    if geometry:
        require(PAIR[1] not in labels and any(k in labels for k in ('combined', 'hidden')),
                'choose a layout for hidden or combined, or use the registered pair')
    require('rate' not in request or geometry >= 2, 'rate requires a rotating layout')
    rate = a.integer(request.get('rate', 8), 'rate', 1, 72000)
    period = a.integer(request.get('period', 0), 'period', 0, 72000)
    require(cohort not in BLOCKS or period == 0, 'expansion schedule is fixed')
    require('challenge_risk' not in request or (cohort not in BLOCKS and PAIR[1] not in labels),
            'the registered rotating_scattered arm has a fixed challenge')
    require('development_risk' not in request or (cohort not in BLOCKS and PAIR[1] not in labels),
            'the registered rotating_scattered arm has fixed development')
    development = r.development_override(request.get('development_risk', r.DEFAULT_DEVELOPMENT_RISK))
    risk = a.integer(request.get('challenge_risk', r.DEFAULT_CHALLENGE_RISK), 'challenge_risk', 0, 1024)
    changed = risk != r.DEFAULT_CHALLENGE_RISK
    complete = len(selected) == len(seeds) >= 2 and set(labels) == set(arms)
    standard = complete and set(labels) == set(r.ARMS)
    # Opt in for the pair. Keep the existing default plans and their digests.
    autopilot = request.get('autopilot', standard)
    require(type(autopilot) is bool and (not autopilot or standard or
            (complete and set(labels) == set(PAIR))),
            'Autopilot needs a complete four-arm or rotating pair panel of at least two founders')
    assignment = dict(zip(seeds, fields))
    tasks = []
    for seed in selected:
        for label in labels:
            special = label == PAIR[1]
            native = 'combined' if special else label
            g = 3 if special else geometry if native in ('hidden', 'combined') else 0
            task = dict(seed=seed, field=assignment[seed], arm=label, native=native,
                        geometry=g, rate=rate if g >= 2 else 8, period=period)
            if changed:
                task['challenge_risk'] = risk
            if development:
                task['development_risk'] = development
            tasks.append(task)
    if reserved is not None and cohort is not None:
        exclusions = reserved.read_text().split()
        require(exclusions and all(k.isascii() and k.isdigit() and int(k) <= a.UINT for k in exclusions),
                'invalid reserved keys')
        keys = set(selected) | {assignment[s] for s in selected}
        require(keys.isdisjoint(map(int, exclusions)), 'external reservation collision')
    kind = ('reference' if not (period or geometry or changed or development) else 'reused origins') if replay else (
        'expansion' if cohort in BLOCKS else 'registered experiment')
    return dict(schema=SCHEMA, request=request, kind=kind, reservation=spec,
                manifest_sha256=a.digest(a.artifacts(spec)['manifest.json']), mode=mode,
                origins=len(selected), arms=labels, autopilot=autopilot, tasks=tasks)


def summary(p, full=False):
    n = len(p['tasks'])
    out = dict(schema=SCHEMA, backend='cpu', kind=p['kind'], plan_sha256=digest(p),
               manifest_sha256=p['manifest_sha256'], founders=p['origins'], assignments=n,
               arms=p['arms'], maximum_ticks=72000*n, mode=p['mode'], autopilot=p['autopilot'])
    if full:
        out['tasks'] = p['tasks']
    return out


@contextmanager
def lock(work, writing):
    descriptor = os.open(work, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_NB | (fcntl.LOCK_EX if writing else fcntl.LOCK_SH))
        except BlockingIOError:
            raise ValueError('campaign busy, use status or stop') from None
        yield
    finally:
        os.close(descriptor)


def regular(file):
    require(file.is_file() and not file.is_symlink() and file.stat().st_nlink == 1,
            'expected a local regular file: '+file.name)
    return file


def publish(directory, target):
    """Make a newly completed unit visible in one rename on a local filesystem."""
    require(not target.exists() and not target.is_symlink(), 'already committed')
    for folder, _, names in os.walk(directory, topdown=False):
        for name in names:
            with regular(Path(folder)/name).open('rb') as src:
                os.fsync(src.fileno())
        fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    directory.rename(target)
    fd = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def adapters():
    files = [r.HERE/k for k in ('campaign.py', 'run.py', 'build.py', 'describe.py', 'review.py',
                                'paired.py', 'expansion/check.py')]
    files.append(r.REPO/'tools/assist/research.py')
    files += [r.HERE.parent/k for k in (
        'experience/opening/run.py', 'experience/duplication/lineage/run.py',
        'experience/duplication/recurrence/driver.py', 'experience/duplication/recurrence/stress.py',
        'autopilot/lifetime/durable/run.py', 'autopilot/finder/run.py', 'autopilot/prospect/policy.py')]
    return files


def snapshot(files):
    # Identity and ctime catch replacements and edit/revert during compilation.
    # Only content hashes persist, so later checkouts can still resume.
    result = {}
    for file in files:
        stat = regular(file).stat()
        result[str(file.relative_to(r.REPO))] = (r.digest(file), stat.st_dev, stat.st_ino, stat.st_ctime_ns)
    return result


def before_build():
    # D4's disposable transformations preserve the include graph. Ask the
    # compiler for the pristine dependencies before the build copies them.
    target = (r.HERE/'world.cpp').relative_to(r.REPO)
    deps = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', target],
                                   cwd=r.REPO, text=True)
    paths = {(r.REPO/name).resolve() for name in deps.replace('\\\n', ' ').split()[1:]}
    return snapshot([*adapters(), *paths])


def sources(listing, *, tree=None, before=None):
    """Pin actual compiler dependencies and adapters independent of Git and release manifests."""
    files = adapters()
    for line in regular(listing).read_text().splitlines():
        checksum, name = line.split('  ', 1)
        file = r.REPO/name
        require(len(checksum) == 64 and file.resolve().is_relative_to(r.REPO), 'source list')
        if tree is not None:
            require(name == str(file.relative_to(r.REPO)) and '..' not in file.parts
                    and checksum == r.digest(regular(tree/name)), 'compiled dependency drift')
        files.append(file)
    require(r.HERE/'world.cpp' in files, 'missing native dependency')
    current = snapshot(files)
    require(before is None or current == before, 'model inputs changed during build')
    return {k: v[0] for k, v in current.items()}


def ledger(path):
    return r.digest(path) if path is not None else None


def check_ledger(path, expected):
    require(ledger(path) == expected, 'restore the original --reserved file and options')


def prepare(work, p, reserved, fingerprint):
    # All writable paths are generated locally. A request never supplies a binary.
    with tempfile.TemporaryDirectory(dir=work.parent, prefix='.d4-build-') as name:
        stage = Path(name)/'prepared'
        for sub in ('reservation', 'cases', 'attempts'):
            (stage/sub).mkdir(parents=True)
        for key, raw in a.artifacts(p['reservation']).items():
            (stage/'reservation'/key).write_bytes(raw)
        (stage/'plan.json').write_bytes(a.encode(p))
        start = time.monotonic()
        before = before_build()
        exe = r.build(Path(name)/'build', p['mode'])
        for path in (exe, exe.with_suffix('.sources')):
            shutil.copy2(path, stage/path.name)
        inputs = sources(stage/(p['mode']+'.sources'), tree=exe.parent/(exe.name+'-source'), before=before)
        native, binary = r.identity(exe)
        require(r.identity(stage/exe.name) == (native, binary), 'staged build drift')
        r.emit(stage/'model.json', dict(plan=digest(p), sources=native.hex(), binary=binary.hex(),
               build_seconds=time.monotonic()-start,
               inputs=inputs, compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip(),
               reserved=fingerprint))
        check_ledger(reserved, fingerprint)
        stage.chmod(0o700)
        publish(stage, work)


def load_plan(work):
    p = a.load(regular(work/'plan.json'))
    require(all((work/k).is_dir() and not (work/k).is_symlink()
                for k in ('reservation', 'cases', 'attempts')), 'missing or redirected campaign directories')
    require(digest(p) == a.load(regular(work/'model.json'))['plan'], 'plan identity drift')
    require(isinstance(p['reservation'], dict)
            and a.verify(work/'reservation', p['reservation']) == p['manifest_sha256'],
            'frozen reservation drift')
    require(plan(p['request'], snapshot=p['reservation']) == p, 'plan no longer resolves identically')
    return p


def check_model(work, p):
    model = a.load(regular(work/'model.json'))
    exe = regular(work/p['mode'])
    listing = regular(exe.with_suffix('.sources'))
    require((r.digest(listing), r.digest(exe)) == (model['sources'], model['binary']),
            'native files changed, restore the original build')
    current = sources(listing)
    if current != model['inputs']:
        names = sorted(k for k in current.keys() | model['inputs'].keys() if current.get(k) != model['inputs'].get(k))
        raise ValueError('model inputs changed, return to the original source: '+', '.join(names[:3]))
    return exe, model


def reference(p):
    if p['kind']=='expansion':
        # The registered 16 blocks have complete reference tables. Resolve
        # only this group and retain exact original counters and hashes.
        from .expansion import archive, ledger
        cohort=p['request']['cohort']
        group=next(k for k,v in archive.GROUPS.items() if cohort in v)
        path=r.HERE/'data/expansion'/group/'worlds'
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            archive.unpack(path,folder,group,'worlds')
            ledger.check(folder/cohort,cohort)
            with (folder/cohort/'results.csv').open() as f:
                return {(int(x['seed']),x['arm']):x for x in csv.DictReader(f)}
    if p['kind'] != 'reference':
        return None
    cohort = p['request']['cohort']
    path = r.HERE/'data'/cohort/'results.csv'
    require(r.digest(path) == a.load(path.with_name('review.json'))['results_sha256'],
            'published reference changed')
    with path.open() as f:
        out = {}
        for x in csv.DictReader(f):
            if 'emit' in x:
                x['attack_attempts'] = x.pop('emit')
            out[int(x['seed']), x['arm']] = x
        return out


def check_native(directory, task, row, model, reference_rows):
    """Independently join the reported data to this world, its raw output and its native frames."""
    seed, field, arm = task['seed'], task['field'], task['arm']
    require(type(row['seed']) is int and type(row['field']) is int and
            (row['seed'], row['field'], row['arm']) == (seed, field, arm), 'assignment drift')
    lines = regular(directory/'output').read_text().splitlines()
    native = dict(line.split() for line in lines)
    require(len(native) == len(lines) and set(native) == set(paired.COUNTS)
            and set(row) == {'seed','arm','field',*native,*paired.FRAMES}
            and all(type(row[k]) is int and int(v) == row[k] for k, v in native.items())
            and all(type(row[k]) is str for k in paired.FRAMES), 'native report')
    paired.physical(row)
    config = r.ecology_header(task['native'], field, task['period'], task['geometry'], task['rate'],
                              task.get('challenge_risk', r.DEFAULT_CHALLENGE_RISK),
                              task.get('development_risk', ()))
    key = bytes.fromhex(model['sources']), bytes.fromhex(model['binary'])
    stages = {'state1': (1, row['at4800']), 'state3': (3, row['entry_active']), 'state4': (4, True)}
    for name in r.STATES:
        file = directory/name
        expected = row[name.replace('.', '_')+'_sha256']
        if name in stages and not stages[name][1]:
            require(not expected and not file.exists() and not file.with_suffix('.sealed').exists(),
                    'impossible save')
            continue
        require(r.digest(regular(file)) == expected, 'native frame changed: '+name)
        if name in stages:
            stage = stages[name][0]
            raw = config + struct.pack('<7I', 0x35435544, 1, seed, stage, 2400, 24, 14400)
            with file.open('rb') as f:
                require(f.read(len(raw)) == raw, 'checkpoint configuration drift')
            if stage != 4:
                regular(file.with_suffix('.sealed'))
                require(a.digest(r.restore(directory, seed, stage, key)) == expected, 'sealed save drift')
    if reference_rows is not None:
        archived = reference_rows[seed, arm]
        require({k: str(v) for k,v in row.items()} == archived, 'published replay mismatch')


def committed(work, p):
    expected = {f'{i:06}' for i in range(len(p['tasks']))}
    cases = work/'cases'
    require(cases.is_dir() and not cases.is_symlink(), 'invalid commit directory')
    dirs = list(cases.iterdir())
    found = {f.name for f in dirs if f.is_dir() and not f.is_symlink()}
    require(found <= expected and len(found) == len(dirs), 'unassigned world directory')
    return {int(name) for name in found}


def recoverable(older, seed, key):
    """A second interruption may leave an older attempt with a later sealed save."""
    options = []
    for d in older:
        path = d/'native'
        require(d.is_dir() and not d.is_symlink() and not path.is_symlink(), 'unsafe prior attempt')
        if path.is_dir():
            require(not any(f.is_symlink() for f in path.iterdir()), 'symlinked recovery files')
            stage = 0
            for i, name in r.CHECKPOINTS.items():
                seal = path/(name+'.sealed')
                if seal.exists():
                    regular(seal)
                    r.restore(path, seed, i, key)
                    stage = max(stage, i)
            options.append((stage, path))
    return max(options, default=(0, None))


def execute(work, exe, model, item, ref):
    i, task = item
    pending = work/'attempts'/f'{i:06}'
    pending.mkdir(exist_ok=True)
    require(not pending.is_symlink(), 'symlinked attempt')
    older = sorted(pending.iterdir())
    attempt = pending/f'{len(older):06}'
    attempt.mkdir()
    dest = attempt/'native'
    start = time.monotonic()
    stage, previous = recoverable(older, task['seed'], r.identity(exe))
    worker = r.simulate if previous is None else r.recover
    args = [exe, dest] if previous is None else [exe, previous, dest]
    try:
        row = worker(*args, task['seed'], task['native'], task['field'], task['period'],
                     geometry=task['geometry'], rate=task['rate'],
                     challenge_risk=task.get('challenge_risk', r.DEFAULT_CHALLENGE_RISK),
                     development_risk=task.get('development_risk', r.DEFAULT_DEVELOPMENT_RISK))
        require(row['arm'] == task['native'], 'unexpected arm')
        row['arm'] = task['arm']
        check_native(dest, task, row, model, ref)
        receipt = dict(index=i, task=task, model=digest(model), row=row, output=r.digest(dest/'output'),
                       attempt=len(older), recovered_stage=stage, seconds=time.monotonic()-start)
        r.emit(attempt/'receipt.json', dict(data=receipt, sha256=digest(receipt)))
        publish(attempt, work/'cases'/f'{i:06}')
    except (Exception, KeyboardInterrupt) as exc:
        if attempt.exists():
            r.emit(attempt/'failure.json', dict(index=i, error=type(exc).__name__, seconds=time.monotonic()-start))
        raise


def read_case(work, model, item, ref):
    i, task = item
    case = work/'cases'/f'{i:06}'
    doc = a.load(regular(case/'receipt.json'))
    receipt = doc['data']
    require(doc['sha256'] == digest(receipt) and receipt['model'] == digest(model)
            and receipt['index'] == i and receipt['task'] == task, 'committed identity changed')
    directory = case/'native'
    require(not directory.is_symlink() and r.digest(regular(directory/'output')) == receipt['output'],
            'committed output changed')
    row = receipt['row']
    check_native(directory, task, row, model, ref)
    order = ['seed', 'arm', 'field', *(line.split()[0] for line in (directory/'output').read_text().splitlines()),
             *(s.replace('.', '_')+'_sha256' for s in r.STATES)]
    return {k: row[k] for k in dict.fromkeys([*order, *row])}


def finish(work, p, model, rows, folder, writing):
    stream = io.StringIO()
    table = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
    table.writeheader()
    table.writerows(rows)
    def materialize(name, raw):
        path = folder/name
        if writing:
            with path.open('xb') as f:
                f.write(raw)
        else:
            require(regular(path).read_bytes() == raw, 'join drift: '+name)

    raw = stream.getvalue().encode()
    materialize('results.csv', raw)
    seen = {arm: {x['seed']: int(x['active'] > 0) for x in rows if x['arm'] == arm} for arm in p['arms']}
    pairs = p['reservation']['contrasts']
    summary = dict(plan=model['plan'], model=digest(model), results_sha256=a.digest(raw),
                   assigned=len(rows), ticks=sum(x['ticks'] for x in rows),
                   decisions=sum(x['decisions'] for x in rows),
                   survived={k: sum(v.values()) for k, v in seen.items()},
                   contrasts=[dict(left=l, right=rgt, **a.contrast(seen[l], seen[rgt], len(pairs), False))
                              for l, rgt in pairs if l in seen and rgt in seen])
    if p['autopilot']:
        investigate = paired.review if set(p['arms']) == set(PAIR) else r.review
        review = investigate(work/'reservation/assignments.csv', folder/'results.csv')
        materialize('review.json', a.encode(review))
        summary.update(review_sha256=digest(review), followup=review['followup'])
    materialize('receipt.json', a.encode(summary))
    return summary


def control(work, p, operation):
    pause = work/'STOP'
    complete = (work/'join').is_dir()
    if operation == 'stop' and not complete:
        if pause.exists():
            require(not regular(pause).stat().st_size, 'unexpected pause marker')
        else:
            with pause.open('xb'):
                pass
    count = len(committed(work, p))
    return dict(**summary(p), complete=count, joined=complete, stop_requested=pause.exists(),
                scope='Directory counts only. Use audit to verify the evidence.')


def schedule(items, jobs, pause, worker):
    """Keep up to jobs worlds active. Refill a free slot without waiting for stragglers."""
    pending = iter(items)
    gate = threading.Lock()
    failed = threading.Event()

    def drain():
        rows = {}
        try:
            while True:
                with gate:
                    if failed.is_set() or pause.exists():
                        return rows
                    item = next(pending, None)
                    if item is None:
                        return rows
                rows[item[0]] = worker(item)
        except BaseException:
            failed.set()
            raise

    with ThreadPoolExecutor(jobs) as pool:
        try:
            slots = [pool.submit(drain) for _ in range(min(len(items), jobs))]
            return {i: row for slot in slots for i, row in slot.result().items()}
        except BaseException:
            failed.set()  # also drain in-flight worlds on a driver interrupt
            raise


def process(args, work, p):
    writing = args.operation != 'audit'
    pause = work/'STOP'
    if args.operation == 'resume' and pause.exists():
        require(not regular(pause).stat().st_size, 'unexpected pause marker')
        regular(pause).unlink()
    exe, model = check_model(work, p)
    ref = reference(p)
    found = committed(work, p)
    items = list(enumerate(p['tasks']))
    prior = {i: read_case(work, model, (i, task), ref) for i, task in items if i in found}
    joined = work/'join'
    require(not joined.is_symlink() and (not joined.exists() or len(prior) == len(items)), 'commit missing')
    missing = [item for item in items if item[0] not in found]
    if writing and missing:
        if args.operation == 'resume':
            check_ledger(args.reserved, model['reserved'])
            require(plan(p['request'], args.registry, args.reserved) == p, 'reservation changed')
            check_ledger(args.reserved, model['reserved'])
        def launch(item):
            execute(work, exe, model, item, ref)
            return read_case(work, model, item, ref)
        prior.update(schedule(missing[:args.limit], args.jobs, pause, launch))
    if writing:
        # A long run can outlive an accidental edit outside the operator lock.
        require(digest(load_plan(work)) == digest(p)
                and digest(check_model(work, p)[1]) == digest(model), 'campaign identity changed during run')
        require(committed(work, p) == prior.keys(), 'case inventory changed during run')
    done = len(prior) == len(items)
    out = dict(**summary(p), complete=len(prior), started=len(prior)-len(found),
               joined=joined.exists(), ok=writing or (done and joined.exists()))
    if done:
        rows = [prior[i] for i, _ in items]
        if writing and not joined.exists():
            with tempfile.TemporaryDirectory(dir=work, prefix='.joining-') as name:
                finish(work, p, model, rows, Path(name), True)
                publish(Path(name), joined)
            out['joined'] = True
        if joined.exists():
            out['receipt'] = finish(work, p, model, rows, joined, False)
    out['state'] = 'complete' if out['joined'] else 'paused'
    return out


def command(args):
    op = args.operation
    if op in ('validate', 'plan', 'run'):
        path = Path(args.request)
        if args.request in BLOCKS:
            require(not path.exists() and not path.is_symlink(),
                    'ambiguous block name, use an explicit JSON path or a cohort in JSON')
            req = dict(schema=SCHEMA, cohort=args.request)
        else:
            req = a.load(path)
        fingerprint = ledger(args.reserved) if op == 'run' else None
        p = plan(req, args.registry, args.reserved)
        if op != 'run':
            out = summary(p, args.full)
            if op == 'plan':
                out.update(schedule=p['tasks'][:len(p['arms'])], phase_ticks=[57600, 14400],
                           risk_per_1024=[req.get('development_risk', r.DEFAULT_DEVELOPMENT_RISK),
                                          req.get('challenge_risk', r.DEFAULT_CHALLENGE_RISK)],
                           maximum_seconds_per_attempt=720)
            return dict(ok=True, **out)
    if op in ('run', 'resume'):
        require(args.limit is None or args.limit > 0, 'use a positive world limit')
    work = args.work.resolve()
    require(not args.work.is_symlink() and not work.is_relative_to(r.REPO), 'external private directory required')
    if op == 'run':
        require(not args.registry or not work.is_relative_to(args.registry.resolve()),
                'keep the work directory outside the reservation registry')
        require(not work.exists(), 'work already exists, use resume')
        work.parent.mkdir(parents=True, exist_ok=True)
        prepare(work, p, args.reserved, fingerprint)
    require(work.is_dir() and work.stat().st_uid == os.getuid() and not work.stat().st_mode & 0o077,
            'use the original private run directory')
    p = load_plan(work)
    if op in ('status', 'stop'):
        return control(work, p, op)
    with lock(work, op != 'audit'):
        return process(args, work, p)
