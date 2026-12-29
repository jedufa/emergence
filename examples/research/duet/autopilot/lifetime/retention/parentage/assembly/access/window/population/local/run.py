"""Measure physical access to intact controller components in the historical record."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

from . import native
from .. import history as h, encounters as e
from ......witness import family as fam

check = h.check
HERE = Path(__file__).resolve().parent
ALL = (1 << 1024)-1
WEST = sum(1 << x for x in range(0, 1024, 32))
SITES = tuple(1 << x for x in range(1024))
STAGES = ('adjacent', 'opposite', 'ready', 'eligible', 'mutual', 'space', 'awarded', 'exact')


def east(x):
    return ((x & ~(WEST << 31)) << 1) | ((x & (WEST << 31)) >> 31)


def south(x):
    return ((x << 32) & ALL) | (x >> 992)


def edges(x):
    return (east(x) & x).bit_count() + (south(x) & x).bit_count()


def between(x, y):
    """Two directed counts along each axis duplicate edges internal to the intersection."""
    return ((east(x) & y).bit_count() + (south(x) & y).bit_count()
            + (east(y) & x).bit_count() + (south(y) & x).bit_count() - edges(x & y))


def enumerate_edges(x, y, locations):
    pairs = set()
    while x:
        bit = x & -x
        x ^= bit
        site = bit.bit_length()-1
        for other in fam.neighbors(site):
            if y & SITES[other]:
                pairs.add(tuple(sorted((locations[site], locations[other]))))
    return pairs


def stages(pairs, key, residents, choices, plans, awarded, types):
    counts = dict.fromkeys(STAGES, 0)
    spaces = {tuple(p['parents']) for p in plans if p['sites']}
    for i, j in pairs:
        left, right = residents[i], residents[j]
        opposite = (left.trait < 0) != (right.trait < 0)
        ready = left.act == right.act == 0 and min(left.energy, right.energy) >= 60
        mutual = choices[i] == j and choices[j] == i
        space = (i, j) in spaces
        success = (i, j) in awarded
        exact = success and types[awarded[i, j]] == key
        check(success <= space <= mutual <= (opposite and ready), 'inconsistent courtship')
        for label, yes in zip(STAGES, (True, opposite, ready, opposite and ready,
                                      mutual, space, success, exact), strict=True):
            counts[label] += yes
    return counts


class Series:
    """Keep integer totals and exact expected counts, including ticks without births."""

    def __init__(self):
        self.counts = Counter()
        self.rates = Counter()
        self.first = {}

    def add(self, t, n, occupied, x, y, adjacent, births, details=None):
        ways = e.possible(x.bit_count(), y.bit_count(), (x & y).bit_count())
        check(n >= 2 and adjacent <= min(occupied, ways), 'impossible adjacency count')
        self.rates[n*(n-1)//2] += occupied*ways
        self.counts.update(ticks=1, births=births, possible=ways, occupied=occupied,
                           adjacent=adjacent)
        if details is not None:
            check(details['adjacent'] == adjacent, 'bit count vs enumeration')
            for label, value in details.items():
                if label != 'adjacent':
                    self.counts[label] += value
                if value:
                    self.first.setdefault(label, t)

    def merge(self, other):
        self.counts.update(other.counts)
        self.rates.update(other.rates)
        for k, t in other.first.items():
            self.first[k] = min(self.first.get(k, t), t)

    def expectation(self):
        return sum((Fraction(value, denom) for denom, value in self.rates.items()), Fraction())

    def report(self):
        def compare(value):
            actual = self.counts['adjacent']
            return dict(mean=round(float(value), 6), deficit=actual < value,
                        tenfold=value > 0 and actual*10 <= value)
        return dict(self.counts, first=self.first, anywhere=compare(Fraction(4*self.counts['possible'], 1023)),
                    occupied_sites=compare(self.expectation()))


def summarize(series):
    merged = Series()
    for item in series:
        merged.merge(item)
    return dict(events=len(series), totals=merged.report(),
                deficit=sum(s.counts['adjacent'] < s.expectation() for s in series),
                tenfold=sum(s.report()['occupied_sites']['tenfold'] for s in series))


def gaps(record):
    spans, _ = h.verify(record, record.types)
    out = {}
    for key, series in spans.items():
        if key[0] == key[1] or series[0][0] == h.START:
            continue
        for (_, a), (b, _) in zip(series, series[1:]):
            out[a, b, key] = Series()
    check(len(out) == 436, 'different gap count')
    return out


def evaluate(record, folder):
    receipt = native.validate(folder)
    all_births = native.births(folder)
    intervals = gaps(record)
    starts = defaultdict(list)
    for a, b, key in intervals:
        starts[a+1].append((b, key, intervals[a, b, key]))
    (a0, b0, focus), = [q for q in intervals if q[1]-q[0] == 7686]
    check((a0, b0) == (59924, 67610), 'wrong focal absence')
    bins = [Series() for _ in range(10)]
    gap, before = Series(), Series()
    live = set(record.changes[0][0])
    active = {}
    first = nxt = record.archive['first_child']
    for tick, next_id, threshold, rows in native.frames(folder):
        additions, removals, size = record.changes[tick-h.START]
        live.difference_update(removals)
        people = {row[1]: fam.Resident(*row) for row in rows}
        check(people.keys() == live and len(people) == len(rows) and threshold == 60 and
              next_id == nxt, 'mating clock or roster')
        choices, plans, births, _ = fam.settle(people, nxt)
        check(all(choices[i] == p.partner for i, p in people.items()), 'wrong partner')
        native_rows = all_births.get(tick, ())
        check(sorted(x[1:] for x in births) == sorted(native_rows) and
              sorted(x[2] for x in births) == sorted(additions), 'different children or parents')
        awarded = {}
        for _, _, u, i, j in births:
            check((i, j) == tuple(s//2 for s in record.archive['donors'][u-first]), 'donor order')
            awarded[i, j] = u
        locations = {p.site: u for u, p in people.items()}
        masks = defaultdict(int)
        occupied = 0
        for site, u in locations.items():
            bit = SITES[site]
            occupied |= bit
            l, r = record.pairs[u]
            masks[l] |= bit
            masks[r] |= bit
        n, m, k = len(live), edges(occupied), len(births)
        for end, key, series in starts[tick]:
            check(key not in active, 'overlapping absences')
            active[key] = end, series
        closing = []
        for key, (end, series) in active.items():
            x, y = (masks[z] for z in key)
            check(not x & y and end >= tick, 'absent strands together')
            count = between(x, y)
            series.add(tick, n, m, x, y, count, k)
            if tick == end:
                check(count and any(record.types[u] == key for u in additions), 'missing reunion')
                closing.append(key)
        for key in closing:
            del active[key]
        x, y = (masks[z] for z in focus)
        pairs = enumerate_edges(x, y, locations)
        info = stages(pairs, focus, people, choices, plans, awarded, record.types)
        check(info['exact'] == sum(record.types[u] == focus for u in additions), 'exact births')
        entry = tick, n, m, x, y, between(x, y), k, info
        bins[(tick-h.START-1)//1440].add(*entry)
        if a0 < tick <= b0:
            gap.add(*entry)
            if not gap.counts['awarded']:
                before.add(*entry)
        live.update(additions)
        nxt += k
        check(len(live) == size, 'end of tick')
    check(not active and nxt-first == receipt['births'] == 43746 and
          all(v.counts['ticks'] == b-a for (a, b, _), v in intervals.items()), 'coverage')
    overall = Series()
    for item in bins:
        check(item.counts['ticks'] == 1440, 'short bin')
        overall.merge(item)
    prior = json.loads((HERE.parent/'encounters.json').read_bytes())
    for name, result in [('primary', gap), ('before_first', before), ('complete', overall)]:
        check(result.counts['awarded'] == prior[name]['contacts'] and
              result.counts['births'] == prior[name]['births'], 'contact disagreement')
    check(gap.counts['adjacent'] == intervals[a0, b0, focus].counts['adjacent']
          and gap.first['awarded'] == 65753 and gap.first['exact'] == b0, 'focal discrepancy')
    groups = {}
    for length in (1, 56, 305):
        include = [v for (a, b, _), v in intervals.items() if b-a >= length]
        exclude = [v for v in include if v is not intervals[a0, b0, focus]]
        groups[str(length)] = dict(all=summarize(include), without_longest=summarize(exclude))
    return dict(native=receipt, before_first=before.report(), primary=gap.report(),
                complete=overall.report(), bins=[x.report() for x in bins], groups=groups)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'observations', 'spatial'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    evidence = evaluate(h.load(args.work, args.observations), args.spatial)
    raw = (json.dumps(evidence, sort_keys=True, indent=2)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(raw)
    else:
        check(raw == (HERE/'results.json').read_bytes(), 'spatial evidence drift')
    print('Matched all native choices and births in', evidence['native']['frames'], 'frames')
