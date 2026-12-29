"""Count intact controllers and unordered pairs of different living donors."""

from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
from struct import pack

from ..run import check


class Holders:
    """Update a count of donor pairs whenever an individual arrives or departs."""

    def __init__(self, targets):
        self.admits = defaultdict(set)
        self.owners = defaultdict(set)
        self.targets = targets
        for a, b in targets:
            self.admits[a].add(b)
            self.admits[b].add(a)
        self.pairs = self.intact = 0

    def change(self, uid, pair, add):
        # Remove first or insert last so that uid is never its own partner.
        if not add:
            for x in set(pair):
                self.owners[x].remove(uid)
        partners = set()
        for x in pair:
            for y in self.admits[x]:
                partners.update(self.owners[y])
        self.pairs += len(partners) if add else -len(partners)
        if pair in self.targets:
            self.intact += 1 if add else -1
        if add:
            for x in set(pair):
                self.owners[x].add(uid)


def edges(types, targets):
    """Independently enumerate each pair of controller types, allowing repeats."""
    relevant = {x for pair in targets for x in pair}
    active = [p for p in types if relevant.intersection(p)]
    return [(p, q) for p, q in combinations_with_replacement(active, 2)
            if any(tuple(sorted((a, b))) in targets for a, b in product(p, q))]


def contacts(counts, links):
    return sum(counts[p]*counts[q] if p != q else counts[p]*(counts[p]-1)//2
               for p, q in links)


def identity(living):
    return pack(f'<{len(living)}I', *sorted(living))


def census(entry, endpoint, pairs, targets, recorded, changes):
    """Forward by UID, backward by type. Require exactly the same living IDs."""
    match, exact = (Holders(t) for t in targets)
    live, seen = set(), set()
    states, values = [], []
    for born, dead, size in changes:
        for uid in dead:
            check(uid in live, 'unexpected death')
            live.remove(uid)
            for view in (match, exact):
                view.change(uid, pairs[uid], False)
        for uid in born:
            check(uid not in seen and uid in pairs, 'unexpected birth')
            live.add(uid)
            seen.add(uid)
            for view in (match, exact):
                view.change(uid, pairs[uid], True)
        check(len(live) == size and (bool(states) or live == entry), 'native cohort mismatch')
        values.append((match.intact, match.pairs, exact.intact, exact.pairs))
        states.append(identity(live))
    check(live == set(endpoint) and len(live) == len(endpoint) and seen == set(pairs),
          'endpoint or complete roster drift')

    types = set(pairs.values())
    general, focal = [edges(types, t) for t in targets]
    focal_pair, = targets[1]
    live = set(endpoint)
    for (born, dead, _), row, snapshot in zip(reversed(changes), reversed(values),
                                              reversed(states), strict=True):
        check(identity(live) == snapshot, 'membership drift')
        counts = Counter(pairs[u] for u in live)
        check(row == (len(live & recorded), contacts(counts, general), counts[focal_pair],
                      contacts(counts, focal)), 'reverse census discrepancy')
        live.difference_update(born)
        live.update(dead)
    check(not live, 'extraneous historical members')
    return values


def duration(first, series):
    """Intervals have inclusive endpoints. Empty periods can be temporary."""
    spans = []
    for tick, count in enumerate(series, first):
        if count:
            if spans and tick == spans[-1][1]+1:
                spans[-1][1] = tick
            else:
                spans.append([tick, tick])
    last = spans[-1][1] if spans else None
    peak = max(series)
    return dict(intervals=spans, first=spans[0][0] if spans else None, last=last,
                permanently_empty=None if series[-1] else (last+1 if spans else first),
                temporary_gaps=max(0, len(spans)-1), occupied=sum(b-a+1 for a, b in spans),
                peak=peak, first_peak=first+series.index(peak) if peak else None,
                entry=series[0], endpoint=series[-1])
