"""Offline one-step factorial readout on the living stock panel."""
import argparse
from collections import Counter
import csv
from io import StringIO
from itertools import product
import json
from pathlib import Path

from ..ecology import run as e
from ..living import measure, native as n

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
check = e.check
VALUES = dict(stock=('8', 'abundant'), energy=(16, 128), health=(16, 96), scent=(-16, 16))
FACTORS = tuple(VALUES)
POINTS = tuple(product(n.STOCKS, VALUES['energy'], VALUES['health'], VALUES['scent']))
MODES = ('native', 'silent')


def extract(main, archive):
    """Keep enough of each first choice for a new independent scalar recount."""
    digest, sections = n.read(main, archive)
    first = e.schedule(archive['seed'])[2]
    choices, person = {}, None
    for stock in n.STOCKS:
        record = measure.parse(sections[stock], archive)
        traces = e.audit(record, archive)
        if stock == 'abundant':
            person = record['person']
        check(record['person'] == person, 'entry drift across stocks')
        if person is None:
            continue
        d = traces[first, 'switch'][0]
        other = traces[-first, 'switch'][0]
        check(d['scores'] == other['scores'] and d['features'] == other['features']
              and d['action'] == other['action'] and d['good'] != other['good'], 'first polarity')
        choices[stock] = dict(stock=d['stock'], action=d['action'], features=d['features'],
                              fee=d['fee'], scores=d['scores'])
    return dict(seed=archive['seed'], uid=int(archive['capture']['agent']),
                trace_sha256=digest, person=person, first=choices)


def dot(policy, features, offset):
    return [v + sum(a*b for a, b in zip(policy[i*16:i*16+16], features, strict=True))
            for i, v in enumerate(offset)]


def memory(archive, p):
    cap = archive['capture']
    strands, width, _, _, _, gain = e.late.p.decode(cap)
    genes = [sum(s[i] for s in strands if i < len(s)) for i in range(e.late.p.OFFSETS[width])]
    h = list(map(int, cap['factual_hidden'].split()))
    check(len(p['bridge']) == 4 and p['bridge'][-1] == p['energy'], 'energy prefix')
    for energy in p['bridge']:
        h = e.next_hidden(genes, h, energy)
    check(h == p['hidden'] and len(h) == width == p['width'], 'private state')
    return [gain * sum(e.sign(x)*genes[e.late.p.OFFSETS[i]+2+k] for i, x in enumerate(h))
            for k in range(7)]


def factorial(archive, record):
    p, facts = record['person'], record['first']
    policy, offset = p['policy'], memory(archive, p)
    check(set(facts) == set(n.STOCKS) and len(policy) == 112 and
          all(-128 <= x <= 127 for x in policy), 'stocks or weights')
    check((p['uid'], p['age'], p['slot']) ==
          (record['uid'], int(archive['capture']['age'])+4, int(archive['capture']['slot'])),
          'subject identity')
    f0 = facts['abundant']['features']
    cue = e.schedule(record['seed'])[3][0][0]
    corrected = {}
    for stock, row in facts.items():
        f = row['features'].copy()
        check(len(f) == 16 and row['fee'] in (0, 1) and
              all(f[i] == f0[i] for i in range(16) if i not in (3, 15)), 'unmatched context')
        check(row['stock'] > 64 if stock == 'abundant' else row['stock'] == int(stock), 'stock')
        check(f[:4] == [32, e.clip((p['energy']-row['fee'])//8-16), e.clip(p['health']//4-16),
                        e.clip(row['stock']//4-16)] and f[8] == 16*cue, 'input bins')
        f[1] = e.clip(p['energy']//8-16)
        corrected[stock] = f
        scores = dot(policy, f, offset)
        check(scores == row['scores'] and scores.index(max(scores)) == row['action'], 'factual score')

    panel = {}
    for mode in MODES:
        readings = panel[mode] = {}
        for point in POINTS:
            stock, energy, health, scent = point
            f = corrected[stock].copy()
            f[1], f[2], f[8] = energy//8-16, health//4-16, scent
            scores = dot(policy, f, offset if mode == 'native' else [0]*7)
            for k, s in enumerate(facts[stock]['scores']):
                delta = sum((f[i]-corrected[stock][i])*policy[16*k+i] for i in (1, 2, 8))
                check(s + delta - (offset[k] if mode == 'silent' else 0) == scores[k],
                      'counterfactual mismatch')
            readings[point] = scores
    return panel


def pairs(panel, factor):
    if factor == 'memory':
        for point in POINTS:
            yield panel['silent'][point], panel['native'][point]
        return
    k = FACTORS.index(factor)
    lo, hi = VALUES[factor]
    for point in POINTS:
        if point[k] == lo:
            peer = point[:k]+(hi,)+point[k+1:]
            yield panel[point], panel[peer]


def compare(samples):
    row = Counter()
    for lo, hi in samples:
        a, b = lo.index(max(lo)), hi.index(max(hi))
        row.update(pairs=1, score=int(lo != hi), winner=int(a != b),
                   order=int((lo[5] > lo[0]) != (hi[5] > hi[0])),
                   gather_low=int(a == 5 and b != 5), gather_high=int(a != 5 and b == 5),
                   rest_low=int(a == 0 and b != 0), rest_high=int(a != 0 and b == 0),
                   tied=int(lo.count(max(lo)) > 1 or hi.count(max(hi)) > 1))
    return dict(row)


def effects(archive, record):
    grid = factorial(archive, record)
    for mode in MODES:
        for factor in FACTORS:
            yield dict(mode=mode, factor=factor, **compare(pairs(grid[mode], factor)))
    yield dict(mode='paired', factor='memory', **compare(pairs(grid, 'memory')))


def aggregate(rows):
    results = []
    for mode, factor in dict.fromkeys((r['mode'], r['factor']) for r in rows):
        group = [r for r in rows if (r['mode'], r['factor']) == (mode, factor)]
        data = dict(mode=mode, factor=factor, individuals=len(group))
        for key in ('pairs', 'score', 'winner', 'order', 'gather_low', 'gather_high',
                    'rest_low', 'rest_high', 'tied'):
            data[key] = sum(r[key] for r in group)
        for key in ('score', 'winner', 'order', 'gather_low', 'gather_high'):
            data[key+'_uids'] = sum(r[key] > 0 for r in group)
        diff = [r['gather_low']-r['gather_high'] for r in group]
        data.update(net_low=sum(d > 0 for d in diff), net_high=sum(d < 0 for d in diff),
                    net_equal=sum(d == 0 for d in diff))
        results.append(data)
    return results


def table(rows):
    out = StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('ascii')


def report(records, origins):
    archives, selected, _ = n.assignments()
    planned = [r for census in archives.values() for r in census]
    check([o['seed'] for o in origins] == [str(r['seed']) for r in planned], 'origin accounting')
    ids = {int(o['seed']): o for o in origins}
    check(len(ids) == len(planned) == 512, 'duplicate origin')
    for origin in planned:
        if not origin['capture']:
            check(ids[origin['seed']]['status'] ==
                  ('ineligible' if origin['sample_active'] else 'lost'), 'early losses')
    rows = []
    for r, archive in zip(records, selected, strict=True):
        seed = archive['seed']
        entry = ids[seed]
        check(seed == r['seed'] and r['uid'] == int(entry['uid']) == int(archive['capture']['agent'])
              and r['trace_sha256'] == entry['trace_sha256'], 'entry identity')
        if r['person'] is None:
            check(not r['first'] and entry['status'] == 'entry_loss', 'lost subject')
            continue
        check(entry['status'] == 'exposed' and all(r['person'][key] == int(entry[key]) for key in
              ('slot', 'width', 'age', 'energy', 'health', 'lifespan', 'uptake', 'movement', 'removed')),
              'living snapshot')
        for data in effects(archive, r):
            rows.append(dict(seed=seed, uid=r['uid'], **data))
    population = Counter(r['status'] for r in origins)
    check(len(rows) == 9*population['exposed'], 'missing readout')
    patterns = {}
    for mode in MODES:
        masks = {r['seed']: [] for r in rows}
        for row in rows:
            if row['mode'] == mode and row['winner']:
                masks[row['seed']].append(row['factor'])
        patterns[mode] = Counter('+'.join(x) or 'none' for x in masks.values())
    artifacts = {'entries.jsonl': b''.join(map(e.emit, records)), 'individuals.csv': table(rows),
                 'totals.csv': table(aggregate(rows))}
    info = dict(protocol='duet.needs.readout.v1', scope='offline substitutions only', origins=len(ids),
                population=population, profiles=patterns, points_per_uid=len(MODES)*len(POINTS),
                hashes={k: e.digest(v) for k, v in artifacts.items()})
    artifacts['summary.json'] = (json.dumps(info, sort_keys=True, indent=2)+'\n').encode()
    return artifacts


def verify(folder=DATA, main=None, record=False):
    if main is not None:
        records = [extract(main, r) for r in n.assignments()[1]]
    else:
        check(not record, 'record needs native transcript directory')
        records = [json.loads(r) for r in (folder/'entries.jsonl').read_bytes().splitlines()]
    with (n.HERE/'data/origins.csv').open() as f:
        artifacts = report(records, list(csv.DictReader(f)))
    if record:
        folder.mkdir(exist_ok=True, parents=True)
        for name, body in artifacts.items():
            e.late.save(folder/name, body)
    for name, body in artifacts.items():
        check((folder/name).read_bytes() == body, f'{name} drift')
    return json.loads(artifacts['summary.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=DATA)
    cli.add_argument('--main', type=Path, help='re-extract from living.native main output')
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = verify(args.folder, args.main, args.record)
    print(result['protocol'], result['population'], result['points_per_uid'], 'points per UID')
