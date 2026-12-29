"""Bound the difference in correct choices over the common part of each window."""
from collections import Counter
from itertools import product

from . import run

PLAN = '5c4095325a0eafc81b7c498070840c18c3bb3fe5dd47741f3e78f1dd84e23f3e'


def prefix(n, k, m):
    """Extrema given only k hits on n decisions, of which the first m are shared."""
    run.check(0 <= m <= n <= 16 and 0 <= k <= n, 'invalid counts')
    return max(0, k-(n-m)), min(k, m)


def bounds(n, k, r, h):
    common = min(n, r)
    lo, hi = prefix(n, k, common)
    other_lo, other_hi = prefix(r, h, common)
    return common, lo-other_hi, hi-other_lo


def compare(left, right, windows):
    out = Counter()
    for i in windows:
        n, k = left[f'live{i}'], left[f'correct{i}']
        r, h = right[f'live{i}'], right[f'correct{i}']
        m, low, high = bounds(n, k, r, h)
        out.update(common=m, switch_only=n-m, reset_only=r-m, delta=k-h, low=low, high=high)
    # A pooled pair is equal only when it has equal exposure in each window.
    equal = out['switch_only'] == out['reset_only'] == 0
    out.update(equal_pairs=int(equal), equal_positive=int(equal and out['common'] > 0),
               equal_delta=out['delta'] if equal else 0)
    return out


def reduce_group(people, signs, observations):
    origins = []
    total = Counter()
    for seed in people:
        combined = Counter()
        for sign in signs:
            combined.update(observations[seed, sign])
        origins.append(combined)
        total.update(combined)
    wins = sum(r['low'] > 0 for r in origins)
    losses = sum(r['high'] < 0 for r in origins)
    ties = sum(r['low'] == r['high'] == 0 for r in origins)
    return dict(entrants=len(people), pairs=len(people)*len(signs), **total,
                common_origins=sum(r['common'] > 0 for r in origins),
                equal_positive_origins=sum(r['equal_positive'] > 0 for r in origins),
                equal_nonzero_origins=sum(r['equal_delta'] != 0 for r in origins),
                wins=wins, losses=losses, ties=ties, uncertain=len(people)-wins-losses-ties,
                omit_one_low=total['low']-max(r['low'] for r in origins),
                omit_one_high=total['high']-min(r['high'] for r in origins))


def render(here=run.HERE):
    run.read(here/'EXPOSURE.md', PLAN)
    origins, copies, _, _ = run.load(here)
    entrants = [o for o in origins if o['status'] == 'exposed']
    rows = []
    for stock, windows in product(run.STOCKS, ((1, 2), (1,), (2,))):
        observations = {}
        for o, p in product(entrants, run.SIGNS):
            key = (o['seed'], o['uid'], stock, p)
            observations[o['seed'], p] = compare(copies[(*key, 'switch')], copies[(*key, 'reset')], windows)
        for f in ('all', *run.FAMILIES):
            people = [o['seed'] for o in entrants if f == 'all' or o['family'] == f]
            for label, signs in [('both', run.SIGNS), ('minus', (-1,)), ('plus', (1,))]:
                stats = reduce_group(people, signs, observations)
                rows.append(dict(stock=stock, family=f, polarity=label,
                                 window='both' if len(windows) == 2 else windows[0], **stats))
    return run.encode(rows)


if __name__ == '__main__':
    run.check(render() == (run.HERE/'exposure.csv').read_bytes(), 'exposure drift')
    print('Common-position bounds reproduced.')
