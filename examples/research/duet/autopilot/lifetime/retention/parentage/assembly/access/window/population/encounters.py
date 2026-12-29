"""Fixed-count contact baselines in one recorded population."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from . import history as h

check = h.check
HERE = Path(__file__).resolve().parent


def possible(a, b, both):
    """Count each unordered pair of different individuals with a valid orientation once."""
    check(0 <= both <= min(a, b), 'invalid overlap')
    return a*b-both-both*(both-1)//2


def side(a, b, ab, x, y, xy):
    return a*y+b*x-ab*xy


def distribution(counter, left, right):
    return counter[left], counter[right], counter[tuple(sorted((left, right)))]


def change(count, pair, delta):
    for strand in set(pair):
        count[strand] += delta
    count[tuple(sorted(pair))] += delta


def census(record):
    live = Counter()
    baselines = {}
    births = record.archive['first_child']
    total = 0
    prev_size = 0
    for t, (added, removed, size) in enumerate(record.changes, h.START):
        if t > h.START and added:
            left, right, actual, parents = Counter(), Counter(), Counter(), set()
            for u in added:
                a, b = [v//2 for v in record.archive['donors'][u-births]]
                check(a != b and a not in parents and b not in parents, 'same parent twice in tick')
                parents.update((a, b))
                change(left, record.pairs[a], 1)
                change(right, record.pairs[b], 1)
                for key in {tuple(sorted(v)) for v in product(record.pairs[a], record.pairs[b])}:
                    actual[key] += 1
            check(len(parents) == 2*len(added) <= prev_size, 'parent coverage')
            baselines[t] = prev_size, len(added), live.copy(), left, right, actual
            total += len(added)
        for u in removed:
            change(live, record.pairs[u], -1)
        for u in added:
            change(live, record.pairs[u], 1)
        live = Counter({k:v for k,v in live.items() if v})
        check(all(value > 0 for value in live.values()), 'membership')
        prev_size = size
    check(total == 43746, 'missing contacts')
    return baselines


def terms(snapshot, key):
    n, k, live, left, right, actual = snapshot
    a, b, both = distribution(live, *key)
    l = distribution(left, *key)
    r = distribution(right, *key)
    joined = tuple(x+y for x, y in zip(l, r, strict=True))
    ways = possible(a, b, both)
    pool = possible(*joined)
    across = side(*l, *r)
    check(actual[key] <= min(pool, ways, across) and actual[key] <= k, 'contact counts')
    check(k != 1 or pool == across == actual[key], 'one-birth equivalence')
    # K * pool / choose(2K,2) reduces to pool / (2K-1).
    return k, actual[key], [(k*ways, n*(n-1)//2), (pool, 2*k-1), (across, k)], both


class Totals:
    labels = ('living', 'parents', 'sides')

    def __init__(self):
        self.counter = Counter()
        self.ratios = [Counter() for _ in self.labels]

    def add(self, values):
        k, actual, numbers, both = values
        self.counter.update(births=k, contacts=actual, ticks=1, single_ticks=int(k == 1),
                            single_contacts=actual*int(k == 1), with_intact=int(both > 0))
        for (num, den), table in zip(numbers, self.ratios, strict=True):
            table[den] += num

    def baseline(self, index):
        return sum((Fraction(n, d) for d, n in self.ratios[index].items()), Fraction())

    def merge(self, other):
        self.counter.update(other.counter)
        for target, source in zip(self.ratios, other.ratios, strict=True):
            target.update(source)

    def report(self):
        def summary(index):
            expected = self.baseline(index)
            return dict(expected=round(float(expected), 6),
                        observed_less=self.counter['contacts'] < expected,
                        tenfold=10*self.counter['contacts'] <= expected and expected > 0)
        return dict(self.counter, **{name:summary(i) for i, name in enumerate(self.labels)})


def describe(items):
    total = Totals()
    for x in items:
        total.merge(x)
    return dict(gaps=len(items), pooled=total.report(),
                deficit_counts={name: sum(x.counter['contacts'] < x.baseline(i) for x in items)
                                for i, name in enumerate(Totals.labels)})


def calculate(record):
    spans, _ = h.verify(record, record.types)
    counts, records = census(record), []
    for key in sorted(spans):
        series = spans[key]
        if series[0][0] == h.START or key[0] == key[1]:
            continue
        for (_, a), (b, _) in zip(series, series[1:]):
            total, wait = Totals(), Totals()
            for t in range(a+1, b+1):
                if t in counts:
                    row = terms(counts[t], key)
                    check(not row[3], 'pair present during gap')
                    total.add(row)
                    if total.counter['contacts'] == 0:
                        wait.add(row)
            check(total.counter['contacts'] >= 1, 'no encounter at return')
            records.append((b-a, total, wait, key))
    check(len(records) == 436, 'unequal pair returns')
    longest = max(g for g, *_ in records)
    (primary, before, key), = [row[1:] for row in records if row[0] == longest]
    check(longest == 7686 and primary.counter['contacts'] == 4, 'longest gap')
    sections = [Totals() for _ in range(10)]
    for t, snapshot in counts.items():
        sections[(t-h.START-1)//1440].add(terms(snapshot, key))
    full = Totals()
    for row in sections:
        full.merge(row)
    check(full.counter['births'] == 43746, 'fixed bins')
    return dict(primary=primary.report(), before_first=before.report(), complete=full.report(),
                tenths=[row.report() for row in sections],
                ranges={str(cut): describe([x for g,x,_,_ in records if g >= cut])
                        for cut in (1, 56, 305)}, plan_sha256=h.w.digest((HERE/'ENCOUNTERS.md').read_bytes()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    file = HERE/'encounters.json'
    result = calculate(h.load(args.work, args.observations))
    raw = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with file.open('xb') as f:
            f.write(raw)
    check(raw == file.read_bytes(), 'different encounter counts')
    print(result['primary'])
