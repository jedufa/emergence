"""Supplementary first-difference check on the existing frozen switch and reset traces."""
import argparse
import csv
import json
from pathlib import Path

from . import native as n, run

check = n.check
DETAIL = run.DATA/'reset.csv'


def vector(values):
    return ' '.join(map(str, values))


def values(text):
    return list(map(int, text.split()))


def verify_row(r, cap):
    """Check all seven score differences using only the two transmitted strands."""
    w = int(cap['width'])
    h, alt = values(r['hidden']), values(r['reset_hidden'])
    s, t = values(r['scores']), values(r['reset_scores'])
    check(0 < w == len(h) == len(alt) and len(s) == len(t) == 7, 'reset snapshot dimensions')
    check((s.index(max(s)), t.index(max(t))) == (int(r['action']), int(r['reset_action']))
          and r['action'] != r['reset_action'], 'unchanged or incorrect winner')
    check(not int(r['boundary']) or not any(alt), 'uncleared state')
    strands = [values(cap[key]) for key in ('first_strand', 'second_strand')]
    signs = [(x > 0)-(x < 0)-(y > 0)+(y < 0) for x, y in zip(h, alt, strict=True)]
    for k in range(7):
        delta = 0
        for i, diff in enumerate(signs):
            index = i*(i+9)+2+k
            delta += diff*sum(side[index] for side in strands if index < len(side))
        check(s[k]-t[k] == int(cap['gain'])*delta, 'reset score decomposition')


def read_pair(lines):
    pairs = {}
    key = None
    for line in lines:
        if line.startswith('branch '):
            sign, index = values(line[7:])
            key = (sign, index) if index in (0, 4) else None
            if key:
                pairs[key] = []
        elif key and line.startswith('step '):
            pairs[key].append(values(line[5:]))
    return pairs


def differences(archive, raw, expected, schedule):
    seed = archive['seed']
    cap = archive['capture']
    width = int(cap['width'])
    a, b = schedule
    for stock, lines in raw.items():
        pairs = read_pair(lines)
        for pol in (-1, 1):
            normal, reset = pairs.get((pol, 0), []), pairs.get((pol, 4), [])
            ref = expected[seed, stock, pol]
            check(len(reset) == int(ref['ticks']), 'reset exposure')
            for i, (x, y) in enumerate(zip(normal, reset)):
                # UID, tick, age, origin site, cue, offer, stock, energy, fee, health,
                # then the 16 features. The destination can change with the action.
                check(all(x[k] == y[k] for k in (0, 1, 2, 3, 5, 6, 7, 9, 10, 14))
                      and x[-23:-7] == y[-23:-7], 'pre-choice drift')
                if x[8] == y[8]:
                    check(x[4] == y[4] and x[11:18] == y[11:18], 'outcome drift before split')
                    continue
                check(i >= a and str(i) == ref['arm_split'], 'wrong first difference')
                r = dict(seed=seed, uid=int(cap['agent']), stock=stock, polarity=pol, first=i,
                         boundary=int(i in (a, b)), action=x[8], reset_action=y[8],
                         hidden=vector(x[18:18+width]), reset_hidden=vector(y[18:18+width]),
                         scores=vector(x[-7:]), reset_scores=vector(y[-7:]))
                verify_row(r, cap)
                yield r
                break
            else:
                check(not ref['arm_split'] and len(reset) == len(normal), 'missing first difference')


def verify(work=None, record=False):
    check(not record or work is not None, 'record needs native traces')
    _, selected, _ = n.assignments()
    with (run.DATA/'branches.csv').open() as f:
        expected = {(int(r['seed']), r['stock'], int(r['polarity'])): r
                    for r in csv.DictReader(f) if r['arm'] == 'reset'}
    with (run.DATA/'origins.csv').open() as f:
        origins = {int(r['seed']): r for r in csv.DictReader(f)}
    check(len(expected) == 1280, 'missing pairs')
    if work:
        changed = []
        for archive in selected:
            entry = origins[archive['seed']]
            digest, raw = n.read(work/'main', archive)
            check(digest == entry['trace_sha256'], 'source transcript')
            changed.extend(differences(archive, raw, expected, (int(entry['first']), int(entry['second']))))
        body = run.table(changed)
        if record:
            n.census.save(DETAIL, body)
        check(DETAIL.read_bytes() == body, 'reset receipt drift')
    with DETAIL.open() as f:
        rows = list(csv.DictReader(f))
    caps = {r['seed']: r['capture'] for r in selected}
    seen = set()
    for r in rows:
        seed = int(r['seed'])
        key = (seed, r['stock'], int(r['polarity']))
        check(key not in seen and expected[key]['arm_split'] == r['first'] and
              r['uid'] == caps[seed]['agent'], 'incorrect pair')
        seen.add(key)
        check(int(r['boundary']) == (r['first'] in (origins[seed]['first'], origins[seed]['second'])),
              'reset timing')
        verify_row(r, caps[seed])
    check(seen == {k for k, v in expected.items() if v['arm_split']}, 'reset coverage')
    return dict(pairs=len(expected), changes=len(rows), uids=len({k[0] for k in seen}),
                immediate=sum(int(r['boundary']) for r in rows),
                rest_gather=sum({r['action'], r['reset_action']} == {'0', '5'} for r in rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    print(json.dumps(verify(args.work, args.record), sort_keys=True))
