"""Reconcile an exact impulse law with two independent lifetime recordings."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import case as c

HERE, r, d, check = c.HERE, c.r, c.d, c.check
EXPECTED = [(1, {}), (1, {0:-1}), (1, {0:-1,1:-1}), (-1, {0:-1,1:-1,2:-1,3:-1}),
            (1, {0:-1,1:-1,2:-1,4:1}), (1, {1:-1,3:-1})]


def impulse(s, h):
    check(h >= 0, 'negative elapsed time')
    return s*((-1,-2,5)[h] if h < 3 else 6*(-1)**h)


def scalar(history):
    """Unbounded recurrence derived from the recorded controller signs."""
    a = b = y = last = 0
    for value in history:
        fourth = -value-3*a+3*b-y-last
        second_diff = value-2*a+b
        yield (value, value-a, second_diff, fourth, second_diff, value-a+b-last)
        a, b, y, last = value, a, b, fourth


def classify(before, after, hit, target):
    if hit is None:
        return 'unchanged'
    check(hit['choice'] <= target and hit['before'] != hit['after'], 'first different winner')
    if hit['choice'] < target:
        return 'earlier' if d.strict(hit) else 'earlier_tie'
    if not d.strict(hit):
        return 'target_tie'
    return 'target' if (hit['before'], hit['after']) == (before, after) else 'target_other'


def profile(rows, model, trace, e):
    peak = max(step.energy for step in trace)
    values = set(range(1, peak+1)) | {e.ordinary-1, e.ordinary+1}
    check(min(values) >= 1, 'positive inputs')
    cases = {}
    for value in sorted(values):
        _, hit = d.first_change(rows, model, trace, e.start-1, value, e.choice)
        cases[value-e.ordinary] = classify(e.act, e.alt, hit, e.choice)
    check(cases[0] == 'unchanged' and cases[e.stale-e.ordinary] == 'target', 'control')
    passing = [s for s, tag in cases.items() if tag == 'target']
    def closest(sign):
        return min((s for s in passing if sign*s > 0), key=abs, default=None)
    return dict(max_recorded=peak, tested=len(values), counts=dict(Counter(cases.values())),
                nearest_negative=closest(-1), nearest_positive=closest(1),
                plus_one=cases[1], minus_one=cases[-1])


def audit(pair, trace, e):
    rows, model = r.decode(pair), r.source.model(pair)
    check([(sensor, dict(links)) for sensor, links, _ in rows] == EXPECTED, 'different wiring')
    original = [x.energy for x in trace[:e.choice-1]]
    altered = list(original)
    altered[e.start-1] = e.stale
    s = e.stale-e.ordinary
    peak = 0
    actual = alt = (0,)*6
    deviations = []
    for t, (a, b) in enumerate(zip(scalar(original), scalar(altered), strict=True), 1):
        peak = max(peak, *map(abs, a), *map(abs, b))
        n1, n2 = r.update(rows, actual, original[t-1]), r.update(rows, alt, altered[t-1])
        check(n1 == trace[t].state and n2 == tuple(r.source.e.next_hidden(model[0],alt,altered[t-1])),
              'changed dynamics')
        if a != n1 or b != n2:
            deviations.append(t)
        if t >= e.start:
            delta = impulse(s, t-e.start)
            check(b[3]-a[3] == delta and (t-e.start < 4 or b[5]-a[5] == delta),
                  'symbolic impulse mismatch')
        actual, alt = n1, n2
    return dict(shift=s, delay=c.f.m.delay(e), original=actual[3], altered=alt[3],
                predicted=impulse(s, c.f.m.delay(e)), observed=alt[3]-actual[3],
                updates=len(original), largest_unbounded=peak, deviations=len(deviations),
                first_deviation=deviations[0] if deviations else None,
                no_clipping=peak <= 1023 and not deviations,
                sensitivity=profile(rows, model, trace, e))


def evaluate(record, parentage, traces):
    group, a, b, left, right = c.select(record, parentage)
    previous = json.loads((HERE/'case.json').read_bytes())
    meta, born, lives = d.read(c.n.private_work(traces), group)
    check(previous['native'] == meta and (previous['disappearance'],previous['return_tick']) == (a,b),
          'different witness')
    result = dict(plan=c.n.digest((HERE/'IMPULSE.md').read_bytes()), active=meta['active'])
    for name, e in [('before', left), ('after', right)]:
        pair, trace = group.pairs[e.uid], lives[e.uid]
        check(c.explain(pair, e, trace, born[e.uid]) == previous[name], 'case mismatch')
        result[name] = audit(pair, trace, e)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'observations', 'parentage', 'traces'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    evidence = evaluate(c.f.h.load(args.work, args.observations), args.parentage, args.traces)
    raw = (json.dumps(evidence, sort_keys=True, indent=2)+'\n').encode()
    if args.record:
        with args.record.open('xb') as stream:
            stream.write(raw)
    else:
        check(raw == (HERE/'impulse.json').read_bytes(), 'impulse drift')
    print(evidence['before'], evidence['after'])
