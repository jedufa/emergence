"""Sharp sensitivity to deleting all positions touched by cross-role keys."""
import json

from . import certificates as c
from . import model as m

v, check = m.e.v, m.check
CUTS = (0, 38, 792, 2048, 5120, 8192)


def capacity(keys, cuts):
    """Match across the full schedule before partitioning. Count positions once."""
    first, second = map(set, zip(*keys, strict=True))
    check(len(first) == len(second) == cuts[-1] == len(keys), 'key coverage')
    shared = first & second
    return len(shared), [sum(a in shared or b in shared for a, b in keys[lo:hi])
                         for lo, hi in zip(cuts, cuts[1:])]


def classify(table, side=0):
    """Independently count wins, empty patterns and retained ordinary successes."""
    wins, retained, empty = [0, 0], [0, 0, 0], 0
    copy = {'C', 'XC', 'WC', 'RC'}
    fresh = {'F', 'XF', 'WF', 'RF'}
    for mask, n in table:
        if mask // m.N != side:
            continue
        yes = {label for i, label in enumerate(m.b.CODES) if mask & (1 << i)}
        wins[0] += n * (copy <= yes and fresh.isdisjoint(yes))
        wins[1] += n * (fresh <= yes and copy.isdisjoint(yes))
        empty += n * (not yes)
        for j, k in enumerate(('WC', 'RC', 'XC')):
            retained[j] += n * ({'C', k} <= yes)
    return wins, empty, retained


def check_deletion(rows, slots, keep, upper):
    """Attain the full upper count of one side with no opposing wins remaining."""
    for (wins, empty, _), n in zip(rows, slots, strict=True):
        check(0 <= n-wins[1-keep] <= empty, 'cannot delete opposing wins and pad with zeros')
    check(sum(wins[keep] for wins, _, _ in rows) == upper, 'not a maximizing witness')
    return upper if keep == 0 else -upper


def report():
    shared, capacities = capacity(v.keys(CUTS[-1]), CUTS)
    check(shared == 66 and capacities == [0, 12, 21, 50, 48], 'different touched groups')
    inputs, old, new, _ = m.observed()
    groups = m.h.groups(old)
    early = []
    for name in ('38_792', '792_2048'):
        doc = v.read(m.h.HERE / ('proof_'+name+'.json'))
        bounds = m.h.verify(m.b.observed(groups[name]), doc)
        early.append((bounds, doc['certificates']))
    last = v.read(c.FILE)
    both = c.verify(last, inputs, new)['combined']
    slots = capacities[1:]
    out = dict(shared=shared, touched=slots, remaining=CUTS[-1]-CUTS[1]-sum(slots))
    for keep, rule in enumerate('CF'):
        metric = 'robust_'+rule
        tables = [proofs[metric]['upper']['witness'] for _, proofs in early]
        table = last['tables'][last['proofs']['combined.'+metric][1]['table']]
        rows = [*map(classify, tables), classify(table), classify(table, 1)]
        upper = sum(bounds[metric]['bounds'][1] for bounds, _ in early) + both[metric][1]
        name = 'lower' if keep else 'upper'
        out[name] = dict(gap=check_deletion(rows, slots, keep, upper), wins=[r[0] for r in rows])
        # These three overlaps are measured in each block. Neither table choice matters.
        counts = [r[2] for r in rows]
        check(out.setdefault('retained', counts) == counts, 'changed measured overlaps')
    out['retained_lower'] = [sum(max(0, n-k) for n, k in zip(group, slots, strict=True))
                             for group in zip(*out['retained'], strict=True)]
    return out


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True))
