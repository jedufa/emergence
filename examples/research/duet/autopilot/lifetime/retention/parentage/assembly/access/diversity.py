"""Measure mechanism and action diversity among controller pairs that pass the access test."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import run as x

a, check, HERE = x.a, x.check, x.HERE
r = a.r
VALUES = range(64, 97)


def coefficients(rows):
    transition = tuple((sensor, tuple(links)) for sensor, links, _ in rows)
    motors = tuple(tuple(w-weights[0] for w in weights) for _, _, weights in rows)
    return transition, motors


def first(rows, tape, value, capture=False):
    """Stop only at the first incorrect factual choice or at the terminal decision."""
    state = (0,)*len(rows)
    states, differences = [], []
    for k, (choice, energy, base) in enumerate(tape, 1):
        scores, win, strict = r.score(rows, state, base)
        if capture:
            states.append(state)
            differences.append(tuple(s-scores[0] for s in scores))
        if k == 305 or win != choice:
            return (k if win != choice else 0, win, strict), states, differences
        state = r.update(rows, state, value if k == 9 else energy)
    raise ValueError('incomplete tape')


def terminal(rows, factual, changed, left, right):
    delta = []
    for (_, _, weights), x0, x1 in zip(rows, factual, changed, strict=True):
        change = 96*(r.sign(x1)-r.sign(x0))
        delta.append([change*(w-weights[0]) for w in weights])
    check([l+sum(col) for l, col in zip(left, zip(*delta), strict=True)] == list(right),
          'terminal attribution')
    roles = tuple(i+1 for i, d in enumerate(delta) if d[5])
    fifth = delta[4] if len(delta) >= 5 else [0]*7
    adjusted = [s-d for s, d in zip(right, fifth, strict=True)]
    return roles, adjusted.index(max(adjusted)) != 5, adjusted[5] <= max(adjusted[:5]+adjusted[6:])


def event(pair, tape):
    rows = r.decode(pair)
    baseline, s, p = first(rows, tape, 84, True)
    altered, t, q = first(rows, tape, 78, True)
    check(baseline == (0, 0, True) and altered == (305, 5, True), 'failed response')
    roles, necessary, strict = terminal(rows, s[-1], t[-1], p[-1], q[-1])
    profile, departures = [], []
    for value in VALUES:
        (step, win, unique), _, _ = first(rows, tape, value)
        if (step, win, unique) == (305, 5, True):
            profile.append(value)
        departures.append(step)
    check(78 in profile and 84 not in profile, 'perturbation controls')
    transition, weights = coefficients(rows)
    def digest(seq):
        return a.sha256(json.dumps(seq, separators=(',', ':')).encode()).digest()
    return dict(transition=transition, full=(transition, weights), hidden=digest([s, t]),
                scores=digest([p, q]), roles=roles, necessary=necessary, strict=strict,
                profile=tuple(profile), departures=tuple(departures))


def summary(rows):
    counts = {k: len({r[k] for r in rows})
              for k in ('transition', 'full', 'hidden', 'scores', 'profile', 'departures')}
    contributions = Counter(','.join(map(str, r['roles'])) for r in rows)
    counts.update(pairs=len(rows), contributing_rows=dict(sorted(contributions.items())),
                  fifth_required=sum(r['necessary'] for r in rows),
                  fifth_required_for_strict=sum(r['strict'] for r in rows),
                  response_counts={str(v): sum(v in r['profile'] for r in rows) for v in VALUES},
                  response_size=dict(sorted(Counter(str(len(r['profile'])) for r in rows).items())))
    counts['response_profiles'] = [dict(values=list(key), pairs=n)
                                   for key, n in sorted(Counter(r['profile'] for r in rows).items())]
    if len(rows) == 1:
        counts['first_departure'] = list(rows[0]['departures'])
    return counts


def study(groups, tape):
    check(set(groups) == {'entry', 'ordinary', 'rows', 'new', 'focal'}, 'wrong categories')
    check(groups['focal'] <= groups['ordinary'] <= groups['entry']
          and groups['ordinary'] <= groups['rows'] and groups['new'] <= groups['rows'],
          'impossible nesting')
    cases = {pair: event(pair, tape) for pair in sorted(set.union(*groups.values()))}
    out = {k: summary([cases[p] for p in sorted(v)]) for k, v in groups.items()}
    for key in ('entry', 'rows'):
        check(out[key]['pairs'] == out[key]['response_counts']['78']
              and not out[key]['response_counts']['84'], 'control values')
    return dict(total=len(cases), groups=out,
                access_sha256=a.sha256((HERE/'results.json').read_bytes()).hexdigest(),
                plan_sha256=a.sha256((HERE/'DIVERSITY.md').read_bytes()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    work = cli.parse_args()
    groups = {}
    check(x.run(work.work.resolve(), groups) == json.loads((HERE/'results.json').read_bytes()),
          'different access counts')
    result = study(groups, a.tape())
    path = HERE/'diversity.json'
    payload = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if work.record:
        with path.open('xb') as f:
            f.write(payload)
    check(path.read_bytes() == payload, 'different diversity results')
    print(result['total'], 'passing pairs verified')
