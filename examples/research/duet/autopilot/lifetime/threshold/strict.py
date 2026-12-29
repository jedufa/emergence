"""Post hoc check for rest/gather switches that do not depend on tie order."""
import argparse
import json
from pathlib import Path
import tempfile

from . import transplant as t

check, e, HERE = t.check, t.e, t.HERE
STOCKS = (8, 16, 32, 64, 0)


def margins(scores):
    ordered = sorted(scores, reverse=True)
    return ordered[0]-ordered[1]


def scan(paths, person):
    slope = person['policy'][8::16]
    counts, first = [], None
    for j, stock in enumerate(STOCKS):
        neutral = [e.unpack(paths[f'query{i}'][j], len(person['hidden'])) for i in (0, 1)]
        check(neutral[0]['features'] == neutral[1]['features'], 'different physical inputs')
        hits, strict = 0, 0
        for cue in t.o.s.LEVELS:
            tables = [[a+b*cue for a, b in zip(d['scores'], slope, strict=True)] for d in neutral]
            if {s.index(max(s)) for s in tables} != {0, 5}:
                continue
            hits += 1
            if all(margins(s) > 0 for s in tables):
                strict += 1
                if first is None:
                    first = dict(stock=stock, cue=cue, scores=tables)
        counts.append(dict(stock=stock, hits=hits, strict=strict))
    return counts, first


def audit(rows, original, item, cap, first):
    person = item['person']
    _, _, _, genes, _, _ = t.o.s.resolution(cap, person['policy'])
    j = STOCKS.index(first['stock'])
    neutral = [e.unpack(original[f'query{i}'][j], len(person['hidden'])) for i in (0, 1)]
    features = neutral[0]['features'].copy()
    features[8] = first['cue']
    check(len(rows) == 2 and all(len(side) == 4 for side in rows), 'intervention coverage')
    sides = []
    for i, side in enumerate(rows):
        base = neutral[i]
        probes = []
        for k, row in enumerate(side):
            state = neutral[1-i if k == 2 else i]['hidden']
            d = t.step(row, person, genes, 2, first['cue'], first['stock'], base['before'],
                       base['health'], state, base['site'], 1, silent=k == 3)
            check(d['features'] == features, 'different physical inputs')
            probes.append(d)
        check(probes[0]['scores'] == first['scores'][i], 'strict query drift')
        check(probes[0] == probes[1], 'sham mismatch')
        sides.append(probes)
    check({s[0]['action'] for s in sides} == {0, 5}, 'no action transfer')
    check(all(s[2] == sides[1-i][0] for i, s in enumerate(sides)), 'exchange mismatch')
    check(sides[0][3]['scores'] == sides[1][3]['scores'], 'silent mismatch')
    gaps = [[margins(d['scores']) for d in side] for side in sides]
    check(all(min(g[:3]) > 0 for g in gaps), 'tied active decision')
    return dict(winners=[[d['action'] for d in side] for side in sides], gaps=gaps)


def verify(folder=HERE, *, record=False, replay=False):
    data = (HERE/'transfer.json').read_bytes()
    parent = json.loads(data)
    cases = [(r, c) for r, c in t.o.entries() if r['seed'] in t.DONORS]
    eligible = []
    for item, cap in cases:
        paths = parent['paths'][str(item['seed'])]
        result = t.audit(paths, item, cap)
        check(result in parent['summary'], 'transplant drift')
        if result['exposed'] and result['switches']:
            eligible.append((item, cap, paths, result))
    check(len(eligible) == 1 and len(cases) == 2, 'selected donor coverage')
    item, cap, original, result = eligible[0]
    counts, first = scan(original, item['person'])
    check(first and sum(c['hits'] for c in counts) == sum(r['count'] for r in result['switches']),
          'strict scan coverage')
    path = folder/'strict.json'
    if record or replay:
        rows = None
        for mode in t.f.census.BUILDS:
            with tempfile.TemporaryDirectory() as work:
                exe, stamp = t.build(Path(work), mode)
                check(stamp == parent['stamps'][mode], 'build drift')
                paths = t.observe(exe, item, cap, (first['stock'], first['cue']))
                check({k: v[:5] for k, v in paths.items()} ==
                      {k: v[:5] for k, v in original.items()}, 'changed baseline')
                query = [paths[f'query{i}'][5:] for i in (0, 1)]
                check(rows is None or rows == query, 'build disagreement')
                rows = query
    else:
        rows = json.loads(path.read_bytes())['rows']
    result = audit(rows, original, item, cap, first)
    info = dict(parent_sha256=e.digest(data), seed=item['seed'], uid=item['person']['uid'],
                counts=counts, first=first, rows=rows, result=result)
    body = (json.dumps(info, sort_keys=True, separators=(',', ':'))+'\n').encode()
    if record:
        e.late.save(path, body)
    check(path.read_bytes() == body, 'strict replay drift')
    return counts, first, result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--record', action='store_true')
    mode.add_argument('--replay', action='store_true')
    print(verify(**vars(cli.parse_args())))
