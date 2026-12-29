"""Audit the immutable four-panel interim result and compare it with prior bounds."""
import argparse
import json

from . import certificates as c
from . import model as m


def minimum_sum(inputs, current):
    """Lower bound on two signed rate numerators, one definition per block."""
    left, right = (m.margins(inputs, side) for side in ('left', 'right'))
    m.check(left['F'] == right['F'] > 0 and 0 < left['C'] <= right['C'], 'retention denominators')
    pooled = current['combined']
    return (left['F'] * pooled['C_all'][0] - left['C'] * pooled['F_both'][1]
            - (right['C'] - left['C']) * current['right']['F_both'][1])


def report():
    inputs, old, new, cuts = m.observed()
    current = c.verify(m.e.v.read(c.FILE), inputs, new)
    earlier = m.h.earlier(old)
    unsplit = earlier.pop('2048_8192')
    tightened = {}
    merged = {}
    for key, before in unsplit.items():
        low, high = before['bounds']
        pair = current['combined'][key]
        m.check(low <= pair[0] <= pair[1] <= high, 'weaker than old bound')
        if pair != before['bounds']:
            tightened[key] = before['bounds']
        merged[key] = dict(bounds=pair, attained=pair)
    groups = []
    for side in m.SIDES:
        counts = m.margins(inputs, side)
        groups.append(dict(name=side, counts=counts, intervals=current[side],
                           rate_denominator=counts['C'] * counts['F']))
    # Only the *jointly* optimized interval can replace the old 6,144.
    # Older, disjoint blocks are free to realize their own endpoints.
    m.check(tuple(earlier) == ('0_38', '38_792', '792_2048'), 'old block order')
    for name, skip in [('without_pilot', 1), ('all', 0)]:
        pooled = m.h.pool([*list(earlier.values())[skip:], merged])
        m.check(all(p['bounds'] == p['attained'] for p in pooled.values()), 'older proof gap')
        groups.append(dict(name=name, intervals={k: p['bounds'] for k, p in pooled.items()}))
    return dict(groups=groups, previous_enclosures_tightened=tightened,
                mixed_definition_sum_lower=minimum_sum(inputs, current),
                blank_duration=m.duration(new, cuts))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--json', action='store_true')
    args = cli.parse_args()
    result = report()
    if args.json:
        print(json.dumps(result, sort_keys=True, indent=2))
    else:
        keys = ('exchange_only', 'ordinary_only', 'exchange_single', 'robust_gap')
        print('group', *keys)
        for group in result['groups']:
            print(group['name'], *(group['intervals'][k] for k in keys))
        print('Improved pooled ranges', len(result['previous_enclosures_tightened']))
        print('Ordinary blank minus exchanged blank ticks',
              *(row['ticks'] for row in result['blank_duration'].values()))
