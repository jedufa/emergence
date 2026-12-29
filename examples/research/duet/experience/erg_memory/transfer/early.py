"""Reconstruct the first two post-pilot exchange contrasts without an optimizer."""
from itertools import combinations
import json
from pathlib import Path
import sys

if __package__:
    from .. import analyze as a
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from erg_memory import analyze as a

check = a.v.require
BITS = tuple(1 << i for i in range(10))
B, C, F, XB, XC, XF, WC, RC, WF, RF = BITS
CODES = dict(zip(BITS, (a.BLANK, a.COPY, a.FRESH,
                        (0, 2, 0), (1, 2, 0), (2, 2, 0),
                        (1, 0, 1), (1, 0, 2), (2, 0, 1), (2, 0, 2)), strict=True))
PAIRS = tuple(combinations(BITS, 2))
# Each key requires *all* its set bits. The empty key counts every origin.
KEYS = (0, *BITS, *(i | j for i, j in PAIRS))
PATTERNS = frozenset(range(1 << len(BITS)))
EVENTS = {k: frozenset(p for p in PATTERNS if p & k == k) for k in KEYS}


def prefix(data, n):
    cohort = a.Cohort(n)
    engines = set()
    for plan, record in data.values():
        if plan['founders'] == n and record['state'] == 'completed':
            engines.add(record['engine_sha256'])
            cohort.add(plan, record)
    check(len(engines) == 1, 'missing or mixed engine')
    check(all(cohort.alive[m, 0, 4] == 0 for m in range(3)), 'substitution survivor')
    counts = {0: n, **{i: cohort.alive[x] for i, x in CODES.items()}}
    for i, j in PAIRS:
        both = cohort.intersection(CODES[i], CODES[j])
        if both is not None:
            counts[i | j] = both
    check(n == 38 or len(counts) == len(KEYS), 'missing pair')
    return counts, engines.pop()


def totals(table):
    check(table.keys() <= PATTERNS and all(type(n) is int and n >= 0 for n in table.values()),
          'invalid pattern counts')
    return {k: sum(n for p, n in table.items() if p in event) for k, event in EVENTS.items()}


def identify(counts):
    """Prove a unique histogram by set inclusion, then one unknown at a time."""
    equations = [(EVENTS[k], n) for k, n in counts.items()]
    for i, j in PAIRS:
        if (i | j) in counts:
            for x, y in ((i, j), (j, i)):
                equations.append((EVENTS[x] - EVENTS[y], counts[x] - counts[i | j]))
    check(all(type(n) is int and 0 <= n <= counts[0] for _, n in equations), 'invalid count')
    possible = PATTERNS
    for event, n in equations:
        if n == 0:
            possible -= event
    while True:
        old = possible
        known = [(event & possible, n) for event, n in equations]
        for x, m in known:
            for y, n in known:
                if x < y and m == n:
                    possible -= y - x
        if possible == old:
            break

    table = {}
    while possible:
        old = possible
        for event, n in equations:
            unknown = event & possible
            if len(unknown) == 1:
                p, = unknown
                table[p] = n - sum(k for q, k in table.items() if q in event)
                possible -= unknown
        check(possible != old, 'counts do not resolve every pattern')
    check(counts.items() <= totals(table).items(), 'inconsistent pattern counts')
    return table


def contrast(table):
    """Exchange but no ordinary success, followed by the reverse."""
    def only(x, y):
        return sum(n for p, n in table.items() if p & x and not p & y)
    plain, changed = B | C | F, XB | XC | XF
    return only(changed, plain), only(plain, changed)


def later_pairs(m):
    """All (exchange only, ordinary only) possibilities in the next 1,256."""
    # XB misses F and XF. Exactly the B successes lost under XB lie in F.
    check(m[XB | F] == m[XB | XF] == 0 and m[B] - m[B | XB] == m[B | F] == 2,
          'blank inclusions')
    def subtotal(i, j, k):
        return m[i] + m[j] + m[k] - m[i | j] - m[i | k] - m[j | k]
    check(subtotal(B, C, F) == 55 and subtotal(XB, XC, XF) == 54, 'union constants')
    # For t = |B ∩ C ∩ F|, the XB contribution outside ordinary is b - t.
    b = m[XB] - m[B | XB] - m[C | XB] + m[B | C]
    room = m[XC] - m[C | XC] + m[XF] - m[F | XF]
    check(b == 2 and m[XB] - m[B | XB] == 1 and room == 4, 'exchange counts')
    allowed = {(b - t + k, b + 1 + k) for t in (1, 2) for k in range(room + 1)}
    # Start with a feasible histogram. Four swaps lower both counts by one.
    # A separate optional swap raises the first by one. Check all 56 totals
    # after *every* change. These are possible tables, never individual rows.
    base = {0: 1190, 2: 1, 9: 14, 16: 1, 32: 2, 64: 1, 128: 2, 130: 3, 146: 1, 210: 10,
            218: 1, 219: 3, 256: 1, 260: 1, 438: 1, 466: 1, 512: 1, 528: 1, 548: 2,
            772: 2, 804: 13, 950: 2, 1015: 2}
    steps = [((16, 130, 804, 950), (0, 146, 820, 934)),
             ((32, 130, 772, 934), (0, 162, 804, 902)),
             ((32, 146, 260, 438), (0, 178, 292, 406)),
             ((130, 292, 528, 950), (0, 422, 658, 820))]
    optional = ((9, 218, 804, 1015), (8, 219, 805, 1014))
    attained = set()
    for first in (((), ()), optional):
        table = base.copy()
        for remove, add in (first, *steps):
            for p in remove:
                table[p] -= 1
            for p in add:
                table[p] = table.get(p, 0) + 1
            check(totals(table) == m, 'witness misses observations')
            attained.add(contrast(table))
    check(attained == allowed, 'unattained pair')
    return sorted(attained)


def blocks(data):
    small, middle, large = (prefix(data, n) for n in (38, 792, 2048))
    check(small[1] == middle[1] == large[1], 'engine mismatch')
    pilot = totals(identify(small[0]))
    return ({k: middle[0][k] - pilot[k] for k in KEYS},
            {k: large[0][k] - middle[0][k] for k in KEYS})


def report(data):
    first, second = blocks(data)
    table = identify(first)
    check(contrast(table) == (5, 2), 'early turnover')
    winners = {p: n for p, n in table.items() if p & (XB | XC | XF) and not p & (B | C | F)}
    check(winners == {XC: 2, XF: 2, XF | WF: 1}, 'early exchange winners')
    return dict(first_754=contrast(table), single_exchange=table[XC] + table[XF],
                next_1256=later_pairs(second))


if __name__ == '__main__':
    print(json.dumps(report(a.v.verify())))
