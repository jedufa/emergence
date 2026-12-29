"""Rank every eligible missing controller using information up to the mating census."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from . import run as r

h, check, HERE = r.h, r.check, r.HERE
LABELS = ('abundance', 'near', 'adjacent', 'nearest', 'recency')
WIDTHS = (60, 120, 240)


def lattice(a, b):
    y, x = divmod(a, 32)
    v, u = divmod(b, 32)
    i, j = abs(x-u), abs(y-v)
    return min(i, 32-i)+min(j, 32-j)


def scores(left, right, last):
    """Both inputs are disjoint, nonempty lists of sites at the census."""
    near = adjacent = 0
    smallest = 33
    for a, b in product(left, right):
        d = lattice(a, b)
        near += d <= 4
        adjacent += d == 1
        smallest = min(smallest, d)
    check(0 < smallest <= 32, 'missing side or common carrier')
    check(adjacent == r.between(*(sum(r.SITES[p] for p in side) for side in (left, right))),
          'distance and adjacency disagree')
    return len(left)*len(right), near, adjacent, -smallest, last


def snapshot(pairs, actors, entry, last, t):
    sites = defaultdict(list)
    for _, uid, pos, *_ in actors:
        for strand in set(pairs[uid]):
            sites[strand].append(pos)
    out = {}
    for key, when in last.items():
        a, b = key
        if key in entry or when == t-1 or a == b or a not in sites or b not in sites:
            continue
        check(when < t-1, 'future sighting')
        out[key] = scores(sites[a], sites[b], when)
    return out


def series(record, folder):
    """Freeze each feature table without access to outcomes or any future roster."""
    live = set(record.changes[0][0])
    entry = {record.types[u] for u in live}
    last = {key: h.START for key in entry}
    forecasts = {}
    for t, _, _, actors in r.native.frames(folder):
        additions, removals, size = record.changes[t-h.START]
        live.difference_update(removals)
        if (t-1-h.START) % min(WIDTHS) == 0:
            check(live == {x[1] for x in actors} and len(live) == len(actors), 'census mismatch')
            forecasts[t] = snapshot(record.pairs, actors, entry, last, t)
        live.update(additions)
        check(len(live) == size, 'wrong boundary size')
        for u in live:
            last[record.types[u]] = t
    return forecasts


def outcomes(record, forecasts):
    spans, _ = h.verify(record, record.types)
    births = defaultdict(list)
    for t, (added, _, _) in enumerate(record.changes[1:], h.START+1):
        for u in added:
            births[record.types[u]].append(t)
    (focus,) = [key for key, cover in spans.items() if any(
        x == 59924 and y == 67610 for (_, x), (y, _) in zip(cover, cover[1:]))]
    cases = {}
    for t, table in forecasts.items():
        rows = []
        for key, score in table.items():
            cover = spans[key]
            check(cover[0][0] > h.START and all(not (a <= t-1 < b) for a, b in cover) and
                  max(b-1 for a, b in cover if b < t) == score[-1], 'risk set timing')
            events = births[key]
            index = bisect_left(events, t)
            tick = events[index] if index < len(events) else h.STOP+1
            check(tick == min((a for a, b in cover if a >= t), default=h.STOP+1),
                  'birth and return times differ')
            rows.append((key == focus, score, tick))
        cases[t] = rows
    return cases


def compare(window):
    hit = [scores for scores, yes in window if yes]
    miss = [scores for scores, yes in window if not yes]
    triples = [Counter() for _ in LABELS]
    cross = Counter()
    for x, y in product(hit, miss):
        signs = [(a > b)-(a < b) for a, b in zip(x, y, strict=True)]
        for table, sign in zip(triples, signs, strict=True):
            table[sign] += 1
        cross[signs[0], signs[1]] += 1
    return triples, cross, len(hit)*len(miss)


def summarize(windows):
    flat = [row for window in windows for row in window]
    pooled, all_cross, means = [Counter() for _ in LABELS], Counter(), Counter()
    total = informative = 0
    for window in windows:
        triples, cross, n = compare(window)
        if not n:
            continue
        total += n
        informative += 1
        all_cross.update(cross)
        for k, item in enumerate(triples):
            pooled[k].update(item)
            means[k] += Fraction(2*item[1]+item[0], 2*n)
    def group(rows):
        return dict(cases=len(rows), hits=sum(hit for score, hit in rows))
    def rank(k):
        counts = pooled[k]
        check(sum(counts.values()) == total, 'rank denominator')
        numerator = 2*counts[1]+counts[0]
        return dict(wins=counts[1], losses=counts[-1], ties=counts[0],
                    pooled=round(numerator/(2*total), 6) if total else None,
                    equal_windows=round(float(means[k]/informative), 6) if informative else None)
    value = sum(sign*count for (left, sign), count in all_cross.items())
    value -= sum(left*count for (left, sign), count in all_cross.items())
    check(sum(all_cross.values()) == total, 'comparison grid')
    return dict(windows=len(windows), informative=informative, comparisons=total, all=group(flat),
                nearby=group([row for row in flat if row[0][1]]),
                farther=group([row for row in flat if not row[0][1]]),
                scores={name:rank(k) for k, name in enumerate(LABELS)},
                cross=[[all_cross[a, b] for b in (-1, 0, 1)] for a in (-1, 0, 1)],
                near_gain=round(value/(2*total), 6) if total else None,
                threshold=10*value >= total if total else None)


def evaluate(cases, width):
    starts = list(range(h.START+1, h.STOP+1, width))
    def get(t, omit):
        return [(score, tick < t+width) for focal, score, tick in cases[t] if not (omit and focal)]
    all_windows = [get(t, False) for t in starts]
    mid = len(starts)//2
    check(2*mid*width == h.STOP-h.START, 'split')
    return dict(all=summarize(all_windows), first=summarize(all_windows[:mid]),
                second=summarize(all_windows[mid:]), without_longest=summarize([get(t, True) for t in starts]))


def report(record, folder):
    observations = r.native.validate(folder)
    check(observations == json.loads((HERE/'results.json').read_bytes())['native'], 'archive drift')
    cases = outcomes(record, series(record, folder))
    return dict(plan=h.w.digest((HERE/'FORECAST.md').read_bytes()),
                census=observations['records'][r.native.CENSUS],
                scores={str(w): evaluate(cases, w) for w in WIDTHS})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'observations', 'spatial'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    evidence = report(h.load(args.work, args.observations), args.spatial)
    raw = (json.dumps(evidence, sort_keys=True, indent=2)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(raw)
    else:
        check(raw == (HERE/'forecast.json').read_bytes(), 'forecast evidence drift')
    print('Primary gain', evidence['scores']['120']['all']['near_gain'])
