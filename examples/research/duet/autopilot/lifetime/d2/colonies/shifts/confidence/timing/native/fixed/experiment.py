"""One fixed readout address after harvest. Experimental CPU copies only."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..gate import experiment as g
from ..public_replay import require

HERE = Path(__file__).resolve().parent
MODES = dict(active=0, zero=1, harvest=2, next=3, blind=4, shared=5)
ADDRESSES = [f'row{i}' for i in range(8)]
STATS = [*g.STATS[:-2], 'first_harvest_match', 'first_next_match', 'later_harvest_matches',
         'differing_address', 'spoiled_first', *ADDRESSES]
COMMON = g.METRICS[:-2]
METRICS = [*COMMON, *STATS[len(g.STATS)-2:]]
COLUMNS = ['panel', 'origin', 'policy', *METRICS, 'diagnostic_sha256']


def controller(original):
    edits = [
        ('struct Config {', (HERE/'rows.hpp').read_text()+'\nstruct Config {'),
        ('const int favored=readout(g,c.arm,before,cue);',
         '''const auto owner=field<std::uint64_t>(row,kAgentIdOffset)[j];
    const unsigned pick=gate.begin(j,owner,c.origin,before);
    const int favored=readout(g,c.arm,pick,cue);'''),
        ('s.state[j]=after;', 's.state[j]=after; gate.end(j,feedback,before,after);'),
        ('s.state[child]=0;', 's.state[child]=0; gate.newborn(child,uid);'),
    ]
    for before, after in edits:
        require(original.count(before) == 1, 'source anchor drift')
        original = original.replace(before, after)
    return original


def previous():
    rows = g.read(g.HERE/'worlds.csv')
    require(g.audit(rows) == json.loads((g.HERE/'results.json').read_bytes()), 'gate ledger')
    return {(r['panel'],r['origin'],r['policy']):r for r in rows}


def validate(r):
    require(all(type(r[k]) is int and r[k] >= 0 for k in METRICS), 'nonnegative counts')
    # Reuse the gate population, exposure, ancestry and work accounting.
    late = r['decisions']-r['before_receipt']
    dynamic = r['policy'] == 'active'
    g.validate(dict(r, policy='active' if dynamic else 'early',
                    restricted=0 if dynamic else late, nonzero_bypassed=r['differing_address']))
    n = r['returned']
    require(sum(r[k] for k in ADDRESSES) == n and r['spoiled_first'] <= r['ever_signed'],
            'first choice accounting')
    require(r['first_harvest_match'] <= n and r['first_next_match'] <= n and
            r['first_harvest_match'] <= r['later_harvest_matches'] <= late, 'row agreement')
    if r['policy'] in ('active','next'):
        require(r['first_next_match'] == n, 'first post-harvest state')
    if r['policy'] == 'harvest':
        require(r['first_harvest_match'] == n and r['later_harvest_matches'] == late, 'harvest row')
    if r['policy'] in ('blind','shared'):
        require(r['row0'] == 0, 'blind address')
    if r['policy'] == 'shared':
        require(sum(r[k] > 0 for k in ADDRESSES) == int(n>0), 'one common address')
    if r['policy'] == 'zero':
        require(r['row0'] == n, 'zero address')


def compare_gate(row, state_digest, reference):
    from examples.research.duet.shared import science

    prior = dict(reference)
    digest = prior.pop('diagnostic_sha256')
    require(science.digest(['local-cpu-readout-v1', prior, state_digest]) == digest,
            'earlier diagnostic endpoint')
    require(all(prior[k] == row[k] for k in COMMON) and
            prior['nonzero_bypassed'] == row['differing_address'], 'earlier exposure')


def panel(lib, tag, ordinary_rows, prior):
    from examples.research.duet.shared import science

    g.verify_ordinary(tag, ordinary_rows)
    req, _ = g.load(tag)
    controls = {r['origin']:r for r in ordinary_rows if r['arm'] == 'active'}
    rows = []
    for p, mode in MODES.items():
        for j in req['origins']:
            ref = controls[j] if p == 'active' else None
            w = g.serial(lib, req, j, 'active', mode, STATS, ref)
            r = dict(panel=tag, origin=j, policy=p, **{k: w[k] for k in METRICS})
            validate(r)
            if p in ('active','zero'):
                compare_gate(r, w['digest'], prior[tag,j,'active' if p == 'active' else 'early'])
            r['diagnostic_sha256'] = science.digest(['local-cpu-fixed-row-v1',r,w['digest']])
            rows.append(r)
    require(science.source_sha256() == g.public.PUBLIC, 'source drift')
    return rows


def summary(tag, rows, prior):
    req, control = g.load(tag)
    origins = req['origins']
    require([(r['panel'],r['policy'],r['origin']) for r in rows] ==
            [(tag,p,j) for p in MODES for j in origins], 'all matched assignments in order')
    for r in rows:
        validate(r)
        digest = r['diagnostic_sha256']
        require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'row digest')
        if r['policy'] in ('active','zero'):
            old = prior[tag,r['origin'],'active' if r['policy']=='active' else 'early']
            require(all(old[k] == r[k] for k in COMMON) and
                    old['nonzero_bypassed'] == r['differing_address'], 'ordinary or zero drift')
    alive, totals = {}, {}
    for p in MODES:
        side = [r for r in rows if r['policy'] == p]
        alive[p] = {r['origin'] for r in side if r['alive']}
        totals[p] = {k: sum(r[k] for r in side) for k in METRICS}
        totals[p]['surviving_worlds'] = len(alive[p])
    pairs = {}
    for a, b in combinations(MODES, 2):
        x, y = alive[a], alive[b]
        pairs[a+'_'+b] = dict(first_only=len(x-y), second_only=len(y-x), both=len(x & y),
                               neither=len(origins)-len(x | y))
    margins = {p:len(alive['harvest'])-len(alive[p]) for p in MODES if p != 'harvest'}
    return dict(panel=tag, public_source=g.public.PUBLIC, ordinary_terminal=control['d2']['outcomes_sha256'],
                assigned_per_policy=len(origins), harvest_minus=margins,
                harvest_benchmark=min(margins['next'], margins['blind']) >= 7,
                shared_exceeds_both=len(alive['shared']) > max(len(alive['active']), len(alive['blind'])),
                local_rows_sha256=sha256(g.encode(rows, COLUMNS).encode()).hexdigest(),
                totals=totals, pairs=pairs)


def audit(rows):
    require([r['panel'] for r in rows] == [tag for tag in g.TAGS for _ in range(64*len(MODES))],
            'complete panels')
    prior = previous()
    return {tag: summary(tag,[r for r in rows if r['panel'] == tag],prior) for tag in g.TAGS}


def reproduce(gcc14):
    prior = previous()
    with TemporaryDirectory() as work:
        lib = g.build(Path(work), gcc14, controller, STATS)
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
    print('All assigned fixed rows and paired fates checked.')
