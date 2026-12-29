"""Combine exclusive survival bounds and time contrasts without treating repeats as new."""
import argparse
import json

from . import bounds as h

b, blocks, e, check, t = h.b, h.blocks, h.e, h.check, h.t
ARMS = t.RULES
PREFIX = 5120
GROUPS = ('0_38', '38_792', '792_2048', '2048_5120', '5120_8192')


def structural(data, size):
    subset = t.a.Cohort(size)
    for p, r in data.values():
        if p['founders'] == size and r['state'] == 'completed':
            subset.add(p, r)
    blocks.k.paired(subset)
    subset.alive = {arm: subset.alive[arm] for arm in b.CONDITIONS}
    subset.shared = {k: v for k, v in subset.shared.items() if k <= set(b.CONDITIONS)}
    return subset


def parts(old, new):
    full, mid, start = [structural(data, n)
                        for data, n in ((old, 8192), (new, PREFIX), (old, 2048))]
    left, right = mid.net(start), full.net(mid)
    for block in (left, right):
        check(block.size == 3072, 'unbalanced block')
        blocks.k.paired(block)
    check(tuple(a+b0 for a, b0 in zip(b.observed(left), b.observed(right), strict=True)) ==
          b.observed(full.net(start)), 'partition identity')
    return left, right


def sign(pair):
    return 'positive' if pair[0] > 0 else 'nonpositive' if pair[1] <= 0 else 'open'


def rates(c, results):
    a, f = c.alive[ARMS['C']], c.alive[ARMS['F']]
    report = {}
    if min(a, f) > 0:
        for measure in ('both', 'all'):
            x, y = (results[k+'_'+measure]['bounds'] for k in 'CF')
            # Independent extrema give an enclosure, not necessarily joint endpoints.
            gap = [f*x[0]-a*y[1], f*x[1]-a*y[0]]
            report[measure] = dict(copy_total=a, fresh_total=f, copy=x, fresh=y,
                                   scaled_gap=gap, denominator=a*f, sign=sign(gap))
    return report


def summarize(c, results):
    def predicate(name):
        return sign(results[name]['bounds'])
    margins = {name: c.alive[ARMS[name]] for name in b.CODES}
    return dict(origins=c.size, margins=margins, survival=results, retention=rates(c, results),
                exchange_only=predicate('exchange_only'), ordinary_only=predicate('ordinary_only'),
                stronger=predicate('exchange_exclusive'), consistent_lead=predicate('robust_gap'),
                gaps=[key for key, x in results.items() if x['bounds'] != x['attained']])


def structure(old, new, record=False):
    first = h.groups(old)
    earlier = h.earlier(old)
    prior = h.pool(list(earlier.values()))
    first.pop('2048_8192')
    earlier.pop('2048_8192')
    for key, cohort in zip(GROUPS[-2:], parts(old, new), strict=True):
        first[key] = cohort
        earlier[key] = h.prove(cohort, key, record)
    check(tuple(first) == tuple(earlier) == GROUPS, 'block order')
    result = {k: summarize(first[k], earlier[k]) for k in GROUPS}
    full = structural(old, 8192)
    after = full.net(first['0_38'])
    for k, c, start in [('all', full, 0), ('without_pilot', after, 1)]:
        summary = h.pool(list(earlier.values())[start:])
        result[k] = summarize(c, summary)
    tightened = {}
    for key, pair in prior.items():
        low, high = pair['bounds']
        x, y = result['all']['survival'][key]['bounds']
        check(low <= x <= y <= high, 'weaker bound after split')
        if (x, y) != (low, high):
            tightened[key] = [low, high]
    return dict(blocks=result, previous_ranges_tightened=tightened)


def chronology(old, new):
    start, mid, end = [blocks.collect(data, size) for data, size in
                       ((old, 2048), (new, PREFIX), (old, 8192))]
    left = blocks.difference(mid, start)
    right = blocks.difference(end, mid)
    for arm in ARMS.values():
        check(left[1][arm]+right[1][arm] == end[1][arm]-start[1][arm], 'duration coverage')
    out = {}
    for k, (c, totals) in zip(GROUPS[-2:], (left, right), strict=True):
        check(c.alive[ARMS['LB']] == c.pair(ARMS['LB'], ARMS['B'])['retained'] and
              c.alive[ARMS['LC']] == c.alive[ARMS['LF']] == 0, 'unexpected substitution rescue')
        out[k] = blocks.timing(c, totals)
        out[k]['blank_substitution_successes'] = c.alive[ARMS['LB']]
    return out


def evaluate(old, new, record=False, paired_only=False):
    result = structure(old, new, record)
    if not paired_only:
        result['duration'] = chronology(old, new)
        result['any_both_died_positive'] = any(
            x['joint_failure_ticks_bounds'][0] > 0 for row in result['duration'].values()
            for x in row['intact'].values())
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true')
    cli.add_argument('--paired-only', action='store_true')
    args = cli.parse_args()
    old, new, _ = e.verify(complete=not args.paired_only)
    result = evaluate(old, new, args.record, args.paired_only)
    path = h.HERE/'study.json'
    if not args.paired_only:
        if args.record:
            with path.open('x') as out:
                out.write(json.dumps(result, indent=2, sort_keys=True)+'\n')
        check(e.v.read(path) == result, 'different study results')
    for k, row in result['blocks'].items():
        print(k, *(row['survival'][j]['bounds'] for j in ('exchange_only', 'ordinary_only',
              'exchange_single', 'robust_gap')), row['gaps'])
