"""Diagnostic local CPU build, never a gateway template or a native receipt."""
from argparse import ArgumentParser
import csv
import ctypes as ct
from hashlib import sha256
from io import StringIO
import itertools
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .. import public_replay as public
from ..public_replay import require

HERE = Path(__file__).resolve().parent
TRANSPORT = {
    'a5511': 'ceb5b2c907408158cf2d51e003730e248ba3131e25402eb38e52f2eb676423c7',
    'b5511': 'f52746555aa3a9d4c31c77e0d81aaae709f8238fa9c184fd3cc6b50c1e1e5895',
    'x5511': 'cdd2ee8d92a415f7481d984e1c9895cc0c2703058a24fc0f46b74f5fbecd75c1',
}
TAGS = ('a1155', 'b1155', 'x1155', *TRANSPORT)
MODES = dict(active=0, masked=0, wait=1, early=2, age=3)
STATS = ('invalid births_seen started decisions before_receipt signed_meals '
         'ever_signed returned restricted nonzero_bypassed').split()
METRICS = ['alive', 'physical_ticks', 'births', 'deaths', 'mutations', 'controller_mutations', *STATS[2:]]
COLUMNS = ['panel', 'origin', 'policy', *METRICS, 'diagnostic_sha256']


def load(tag):
    require(tag in TAGS, 'unknown panel')
    if tag not in TRANSPORT:
        return public.load(tag)
    raw = (HERE.parent/'data'/(tag+'.json')).read_bytes()
    require(sha256(raw).hexdigest() == TRANSPORT[tag], 'changed transport inputs')
    record = json.loads(raw)
    return dict(record['proposal']['parameters'], backend='cpu', workers=1), record['summary']


def diagnostic_controller(original):
    """Replace only the readout input and add the private CPU observer."""
    edits = [
        ('struct Config {', (HERE/'readout.hpp').read_text()+'\nstruct Config {'),
        ('const int favored=readout(g,c.arm,before,cue);',
         '''const auto owner=field<std::uint64_t>(row,kAgentIdOffset)[j];
    const bool clamp=gate.begin(j,owner,c.arm,before);
    const int favored=readout(g,c.arm,clamp?0:before,cue);'''),
        ('s.state[j]=after;', 's.state[j]=after; gate.end(j,feedback);'),
        ('s.state[child]=0;', 's.state[child]=0; gate.newborn(child,uid);'),
    ]
    for before, after in edits:
        require(original.count(before) == 1, 'source anchor drift')
        original = original.replace(before, after)
    return original


def build(work, gcc14, controller=diagnostic_controller, stats=STATS):
    from examples.research.duet.shared import runner, science, specialize

    require(science.source_sha256() == public.PUBLIC, 'public source drift')
    specialize.generate(work)
    text = controller((runner.HERE/'controller.hpp').read_text())
    (work/'controller.hpp').write_text(text)
    target = work/'gate.so'
    subprocess.run(['g++-14' if gcc14 else runner.CXX, '-std=c++20', *runner.FLAGS,
                    '-I', work, '-I', runner.HERE, '-shared',
                    runner.HERE.parent/'experience/cuda/reference.cpp', runner.HERE/'host.cpp',
                    '-o', target], cwd=work, check=True, timeout=240)
    lib = runner.library(target, False)
    lib.gate_init.argtypes = [ct.c_uint]
    lib.gate_init.restype = None
    lib.gate_count.argtypes = [ct.POINTER(ct.c_uint64)]
    lib.gate_count.restype = ct.c_uint
    lib.gate_selftest.argtypes = []
    lib.gate_selftest.restype = ct.c_int
    require(lib.gate_count(None) == len(stats) and lib.gate_selftest() == 0, 'intervention self-test')
    return lib


def verify_ordinary(tag, worlds):
    from examples.research.duet.shared import science

    req, summary = load(tag)
    require(science.semantic_sha256(req) == summary['d2']['semantic_sha256'], 'scientific request')
    return public.verify(req, summary, worlds)


def ordinary(tag, gcc14):
    from examples.research.duet.shared import runner, science
    from unittest.mock import patch

    req, _ = load(tag)
    require(science.source_sha256() == public.PUBLIC, 'ordinary source drift')
    with TemporaryDirectory() as work, patch.object(runner, 'CXX', 'g++-14' if gcc14 else runner.CXX):
        result = runner.run(req, Path(work), timeout=req['wall_seconds'])
    require(result['source_sha256'] == public.PUBLIC, 'ordinary build drift')
    verify_ordinary(tag, result['worlds'])
    return result['worlds']


def validate(row):
    r = row
    require(all(type(r[k]) is int and r[k] >= 0 for k in METRICS), 'nonnegative counts')
    require(256+r['births'] == r['deaths']+r['alive'] and r['alive'] <= 512,
            'population accounting')
    require(0 < r['physical_ticks'] <= 2048 and (not r['alive'] or r['physical_ticks'] == 2048),
            'physical clock')
    require(256 <= r['started'] <= 256+r['births'] and
            r['returned'] <= r['ever_signed'] <= r['started'] <= r['before_receipt'] <= r['decisions']
            and r['ever_signed'] <= r['signed_meals'] <= r['decisions'] and
            r['returned'] <= r['decisions']-r['before_receipt'], 'exposure accounting')
    require(r['nonzero_bypassed'] <= r['restricted'] <= r['decisions'], 'readout accounting')
    if r['policy'] == 'age':
        require(r['started'] <= r['restricted'] <= 2*r['started'], 'fixed delay')
    else:
        expected = dict(active=0, masked=r['decisions'], wait=r['before_receipt'],
                        early=r['decisions']-r['before_receipt'])
        require(r['restricted'] == expected[r['policy']], 'wrong gate')


def serial(lib, req, origin, arm, mode, stats, control):
    from examples.research.duet.shared import checkpoint as cp, runner, science

    batch = runner.Batch([runner.configuration(req, origin, arm)])
    lib.founders(*batch.lanes[0])
    lib.gate_init(mode)
    cursor = 0
    for target in [*req['checkpoint_ticks'], req['total_ticks']]:
        require(lib.serial(*batch.lanes[0], target-cursor) == 0, 'serial diagnostic tick')
        cursor = target
        state = batch.state(0)
        if control and target in req['checkpoint_ticks']:
            # Compare the observation-only state under the ordinary local encoding.
            # No checkpoint is exported or claimed for any intervention.
            ref = cp.seal(state, public.PUBLIC, science.semantic_sha256(req), target)
            require(sha256(ref).hexdigest() == control['checkpoints'][str(target)], 'control midpoint')
    w = {}
    runner.summary(state, req, w)
    if control:
        require(w['digest'] == control['digest'], 'control endpoint')
    counts = (ct.c_uint64*len(stats))()
    lib.gate_count(counts)
    w.update(zip(stats, counts))
    require(w['invalid'] == 0 and w['births_seen'] == w['births'] and not w['paid'],
            'UID tracking, child reset or cost')
    return w


def world(lib, req, tag, origin, policy, control):
    from examples.research.duet.shared import science

    arm = 'masked' if policy == 'masked' else 'active'
    w = serial(lib, req, origin, arm, MODES[policy], STATS, control)
    row = dict(panel=tag, origin=origin, policy=policy, **{k: w[k] for k in METRICS})
    validate(row)
    row['diagnostic_sha256'] = science.digest(['local-cpu-readout-v1', row, w['digest']])
    return row


def panel(lib, tag, ordinary_rows):
    from examples.research.duet.shared import science

    verify_ordinary(tag, ordinary_rows)
    req, _ = load(tag)
    controls = {(r['origin'], r['arm']): r for r in ordinary_rows}
    rows = []
    # Verify both unaltered arms for every origin before the first treatment.
    for policy in MODES:
        for origin in req['origins']:
            ref = controls[origin, policy] if policy in ('active', 'masked') else None
            rows.append(world(lib, req, tag, origin, policy, ref))
    require(science.source_sha256() == public.PUBLIC, 'source drift')
    return rows


def encode(rows, columns=COLUMNS):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def read(path, columns=COLUMNS, metrics=METRICS):
    reader = csv.DictReader(path.read_text().splitlines())
    require(reader.fieldnames == columns, 'columns')
    rows = []
    for r in reader:
        require(set(r) == set(columns), 'unexpected columns')
        for k in ('origin', *metrics):
            r[k] = int(r[k])
        rows.append(r)
    return rows


def summary(tag, rows):
    req, control = load(tag)
    origins = req['origins']
    require([(r['panel'],r['policy'],r['origin']) for r in rows] ==
            [(tag,p,j) for p in MODES for j in origins], 'all matched assignments in order')
    for row in rows:
        validate(row)
        digest = row['diagnostic_sha256']
        require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'row digest')
    alive = {}
    totals = {}
    for p in MODES:
        side = [r for r in rows if r['policy'] == p]
        alive[p] = {r['origin'] for r in side if r['alive']}
        totals[p] = {k: sum(r[k] for r in side) for k in METRICS}
        totals[p]['surviving_worlds'] = len(alive[p])
    baseline = {a['arm_id']: a['survived_challenge'] for a in control['arms']}
    require(all(baseline[k] == len(alive[k]) for k in ('active','masked')), 'control survivors')
    paired = {}
    for a, b in itertools.combinations(MODES, 2):
        x, y = alive[a], alive[b]
        paired[a+'_'+b] = dict(first_only=len(x-y), second_only=len(y-x), both=len(x & y),
                                neither=len(origins)-len(x | y))
    matched = next(c for c in control['contrasts'] if c['treatment_arm'] == 'active')
    require(paired['active_masked']['first_only'] == matched['positive_pairs'] and
            paired['active_masked']['second_only'] == matched['negative_pairs'], 'control pairs')
    gap = len(alive['masked'])-len(alive['active'])
    gain = len(alive['wait'])-len(alive['active'])
    return dict(panel=tag, public_source=public.PUBLIC, ordinary_terminal=control['d2']['outcomes_sha256'],
                assigned_per_policy=len(origins), original_gap=gap, wait_minus_active=gain,
                wait_minus_age=len(alive['wait'])-len(alive['age']),
                masked_minus_early=len(alive['masked'])-len(alive['early']),
                recovered_half=2*gain>=gap if gap>0 else None,
                local_rows_sha256=sha256(encode(rows).encode()).hexdigest(),
                totals=totals, pairs=paired)


def audit(rows):
    require([r['panel'] for r in rows] == [tag for tag in TAGS for _ in range(64*len(MODES))],
            'complete panels')
    return {tag: summary(tag,[r for r in rows if r['panel'] == tag]) for tag in TAGS}


def reproduce(gcc14):
    with TemporaryDirectory() as work:
        lib = build(Path(work), gcc14)
        for tag in TAGS:
            worlds = ordinary(tag, gcc14)
            rows = panel(lib, tag, worlds)
            yield from rows
            print(tag, 'replayed', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true', help='also rebuild and rerun all six CPU panels')
    cli.add_argument('--gcc14', action='store_true', help='use g++-14 in the local CPU diagnostic')
    args = cli.parse_args()
    saved = read(HERE/'worlds.csv')
    require(audit(saved) == json.loads((HERE/'results.json').read_bytes()), 'summary mismatch')
    if args.replay:
        require(list(reproduce(args.gcc14)) == saved, 'diagnostic replay mismatch')
    print('All assigned readout schedules and paired fates checked.')
