"""One static bonus benchmark for the fixed-row study. CPU diagnostic only."""
from argparse import ArgumentParser
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..fixed import experiment as f
from ..gate import experiment as g
from ..public_replay import require

HERE = Path(__file__).resolve().parent
ARMS = ('active', 'harvest', 'gather')
METRICS = [*f.COMMON, 'attempts', 'positive', 'spoiled']
COLUMNS = ['panel', 'origin', 'policy', 'initial_sha256', *METRICS, 'diagnostic_sha256']


def controller(original):
    source = f.controller(original)
    edits = [
        ('struct Config {', '''static bool constant_gather;
static std::uint64_t attempts, good, spoiled_meals;
extern "C" void bonus_init(unsigned on) {
    constant_gather=on;
    attempts=good=spoiled_meals=0;
}
extern "C" void bonus_totals(std::uint64_t* out) {
    out[0]=attempts;
    out[1]=good;
    out[2]=spoiled_meals;
}
struct Config {'''),
        ('const int favored=readout(g,c.arm,pick,cue);',
         'const int favored=constant_gather ? 5 : readout(g,c.arm,pick,cue);'),
        ('const int other=readout(g,c.arm,0,cue);',
         'const int other=constant_gather ? 5 : readout(g,c.arm,0,cue);'),
        ('gate.end(j,feedback,before,after);',
         '''gate.end(j,feedback,before,after);
    attempts+=action==5;
    good+=feedback>0;
    spoiled_meals+=feedback<0;'''),
    ]
    for before, after in edits:
        require(source.count(before) == 1, 'source anchor drift')
        source = source.replace(before, after)
    return source


def build(work, gcc14):
    lib = g.build(work, gcc14, controller, f.STATS)
    lib.bonus_init.argtypes = [ct.c_uint]
    lib.bonus_init.restype = None
    lib.bonus_totals.argtypes = [ct.POINTER(ct.c_uint64)]
    lib.bonus_totals.restype = None
    return lib


def previous():
    rows = g.read(f.HERE/'worlds.csv', f.COLUMNS, f.METRICS)
    require(f.audit(rows) == json.loads((f.HERE/'results.json').read_bytes()), 'fixed-row ledger')
    return {(r['panel'],r['origin'],r['policy']):r for r in rows}


def validate(r):
    require(all(type(r[k]) is int and r[k] >= 0 for k in METRICS), 'nonnegative counts')
    g.validate(dict(r, policy='active', restricted=0, nonzero_bypassed=0))
    require(r['positive']+r['spoiled'] == r['signed_meals'] <= r['attempts'] <= r['decisions'],
            'gather accounting')
    for key in ('initial_sha256', 'diagnostic_sha256'):
        value = r[key]
        require(len(value)==64 and all(c in '0123456789abcdef' for c in value), 'invalid digest')


def world(lib, tag, req, j, policy, control, prior, expected):
    from examples.research.duet.shared import runner, science

    batch = runner.Batch([runner.configuration(req, j, 'active')])
    lib.founders(*batch.lanes[0])
    initial = sha256(batch.state(0)).hexdigest()
    if expected is not None:
        require(initial == expected, 'different starting state')
    lib.gate_init(f.MODES['harvest' if policy == 'harvest' else 'active'])
    lib.bonus_init(int(policy == 'gather'))
    cursor = 0
    for target in [*req['checkpoint_ticks'], req['total_ticks']]:
        require(lib.serial(*batch.lanes[0], target-cursor) == 0, 'serial tick')
        cursor = target
    w = {}
    runner.summary(batch.state(0), req, w)
    stats = (ct.c_uint64*len(f.STATS))()
    lib.gate_count(stats)
    w.update(zip(f.STATS, stats))
    require(w['invalid']==0 and w['births']==w['births_seen'] and not w['paid'], 'identity or costs')
    extras = (ct.c_uint64*3)()
    lib.bonus_totals(extras)
    w['attempts'], w['positive'], w['spoiled'] = extras
    if policy == 'active':
        require(w['digest'] == control['digest'], 'ordinary terminal mismatch')
    if policy != 'gather':
        prior_row = dict(prior[tag,j,policy])
        key = prior_row.pop('diagnostic_sha256')
        require(science.digest(['local-cpu-fixed-row-v1', prior_row, w['digest']]) == key and
                all(prior_row[k] == w[k] for k in f.METRICS), 'fixed treatment mismatch')
    row = dict(panel=tag, origin=j, policy=policy, initial_sha256=initial,
               **{k:w[k] for k in METRICS})
    row['diagnostic_sha256'] = science.digest(['local-cpu-gather-v1', row, w['digest']])
    validate(row)
    return row


def panel(lib, tag, ordinary, prior):
    from examples.research.duet.shared import science

    g.verify_ordinary(tag, ordinary)
    req, _ = g.load(tag)
    references = {r['origin']:r for r in ordinary if r['arm']=='active'}
    initial = {}
    rows = []
    for p in ARMS:
        for j in req['origins']:
            r = world(lib,tag,req,j,p,references[j],prior,initial.get(j))
            initial[j] = r['initial_sha256']
            rows.append(r)
    require(science.source_sha256() == g.public.PUBLIC, 'source drift')
    return rows


def summary(tag, rows, prior):
    origins = g.load(tag)[0]['origins']
    require([(r['panel'],r['policy'],r['origin']) for r in rows] ==
            [(tag,p,j) for p in ARMS for j in origins], 'all matched assignments in order')
    initial = {}
    for r in rows:
        validate(r)
        require(initial.setdefault(r['origin'], r['initial_sha256']) == r['initial_sha256'],
                'starting state mismatch')
        if r['policy'] != 'gather':
            saved = prior[tag,r['origin'],r['policy']]
            require(all(saved[k] == r[k] for k in f.COMMON), 'earlier treatment mismatch')
    totals = {}
    side = {}
    for p in ARMS:
        side[p] = [r for r in rows if r['policy'] == p]
        totals[p] = {k:sum(r[k] for r in side[p]) for k in METRICS}
        totals[p]['surviving_worlds'] = sum(r['alive']>0 for r in side[p])
    pairs = {}
    for p in ('active','harvest'):
        a, b = side['gather'], side[p]
        def contrast(k, binary=False):
            def metric(r):
                return int(r[k]>0) if binary else r[k]
            deltas = [metric(x)-metric(y) for x,y in zip(a,b, strict=True)]
            return dict(wins=sum(x>0 for x in deltas), losses=sum(x<0 for x in deltas),
                        ties=deltas.count(0), difference=sum(deltas))
        pairs['gather_minus_'+p] = dict(survival=contrast('alive',True), births=contrast('births'))
    return dict(panel=tag, public_source=g.public.PUBLIC, assigned_per_policy=len(origins),
                local_rows_sha256=sha256(g.encode(rows, COLUMNS).encode()).hexdigest(),
                ceiling=totals['gather']['surviving_worlds']==64,
                birth_prediction=totals['gather']['births']>=totals['harvest']['births'],
                totals=totals, pairs=pairs)


def audit(rows):
    require([r['panel'] for r in rows] == [tag for tag in g.TAGS for _ in range(64*len(ARMS))],
            'complete panels')
    prior = previous()
    return {tag: summary(tag,[r for r in rows if r['panel']==tag],prior) for tag in g.TAGS}


def reproduce(gcc14):
    prior = previous()
    with TemporaryDirectory() as work:
        lib = build(Path(work), gcc14)
        for tag in g.TAGS:
            worlds = g.ordinary(tag, gcc14)
            yield from panel(lib, tag, worlds, prior)
            print(tag, 'replayed', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--replay', action='store_true', help='also rebuild and rerun all six CPU panels')
    cli.add_argument('--gcc14', action='store_true', help='use g++-14 in the local CPU diagnostic')
    args = cli.parse_args()
    saved = g.read(HERE/'worlds.csv', COLUMNS, METRICS)
    require(audit(saved) == json.loads((HERE/'results.json').read_bytes()), 'summary mismatch')
    if args.replay:
        require(list(reproduce(args.gcc14)) == saved, 'diagnostic replay mismatch')
    print('All assigned gather comparisons, paired fates and births checked.')
