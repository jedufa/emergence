"""Measure reunion opportunities and the two physical chains crossing each absence."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median

from . import run as p

h, check, HERE = p.h, p.check, p.HERE


def chains(u, record, a, b):
    result = []
    for side in range(2):
        slot = 2*u+side
        rows = []
        end = b
        while True:
            person = slot//2
            start, death = record.intervals[person]
            check(record.pairs[person][slot%2] == record.pairs[u][side], 'strand drift')
            if rows:
                check(start < end <= death, 'chain continuity')
            rows.append((slot, start, end))
            if start <= a:
                break
            end = start
            slot = record.archive['donors'][person-record.archive['first_child']][slot%2]
        check(sum(end-max(a, start) for _, start, end in rows) == b-a, 'gap span')
        result.append(rows)
    return result


def shared(chains, start):
    """The last birth itself lies outside the gap."""
    def timeline(rows):
        return [s//2 for s, t, u in reversed(rows[1:]) for _ in range(max(t, start), u)]
    # Use just the portion of the two paths beginning at the empty boundary.
    left, right = (timeline(rows) for rows in chains)
    return sum(a == b for a, b in zip(left, right, strict=True))


def contacts(record):
    offered = defaultdict(list)
    for u, donors in enumerate(record.archive['donors'], record.archive['first_child']):
        left, right = (s//2 for s in donors)
        check(left != right, 'single parent')
        t = record.intervals[u][0]
        for x in (left, right):
            begin, end = record.intervals[x]
            check(begin < t <= end, 'parent was not alive')
        counts = Counter(tuple(sorted(pair)) for pair in product(record.pairs[left], record.pairs[right]))
        for key, ways in counts.items():
            offered[key].append((t, u, ways))
    return offered


def holders(record):
    """Compressed balance of distinct live people, not a balance of slots."""
    changes = defaultdict(Counter)
    for uid, pair in record.pairs.items():
        lo, hi = record.intervals[uid]
        for strand in set(pair):
            changes[strand][lo] += 1
            changes[strand][hi] -= 1
    out = {}
    for strand, series in changes.items():
        events, n = [], 0
        for t, delta in sorted(series.items()):
            n += delta
            check(n >= 0, 'carrier count')
            events.append((t, n))
        check(n == 0, 'terminal accounting')
        out[strand] = events
    return out


def minimum(events, lo, hi):
    check(lo < hi, 'invalid gap')
    i = bisect_right(events, (lo, 1024))-1
    j = bisect_right(events, (hi-1, 1024))
    check(0 <= i < j, 'no interval')
    return min(n for _, n in events[i:j])


def gaps(record, spans, members):
    offers, frequency = contacts(record), holders(record)
    for key in sorted(spans):
        series = spans[key]
        for i, ((_, a), (b, _)) in enumerate(zip(series, series[1:]), 1):
            people = [u for u in members[key] if record.intervals[u][0] == b]
            check(people, 'missing return')
            arrivals = []
            equal = key[0] == key[1]
            low = [minimum(frequency[s], a, b) for s in key]
            for u in sorted(people):
                paths = chains(u, record, a, b)
                n_links = [len(rows)-1 for rows in paths]
                check(min(n_links)*511 >= b-a, 'gap exceeds theoretical carrier span')
                joint = shared(paths, a)
                check(min(low) >= 1 and (equal or not joint), 'unavailable contributor')
                arrivals.append(dict(links=n_links, common_ticks=joint,
                    people=len({slot//2 for path in paths for slot, _, _ in path[1:]}),
                    slots=len({slot for path in paths for slot, _, _ in path[1:]})))
            possible = [row for row in offers[key] if a < row[0] <= b]
            counts = dict((child, ways) for t, child, ways in possible)
            check(set(people) <= counts.keys() and len(counts) == len(possible), 'lost opportunity')
            earlier = [t for t, child, ways in possible if t < b]
            yield dict(new=series[0][0] > h.START, equal=equal, episode=i, start=a, end=b,
                       gap=b-a, arrivals=arrivals, minimum_holders=low,
                       common_ticks=any(z['common_ticks'] > 0 for z in arrivals),
                       always_available=not equal or min(low) >= 2,
                       return_choices=[counts[u] for u in sorted(people)], earlier_contacts=len(earlier),
                       earlier_ticks=len(set(earlier)), contacts_at_end=len(possible)-len(earlier),
                       wait_to_first=min([b]+earlier)-a)


def describe(items):
    return dict(events=len(items), births=sum(len(x['arrivals']) for x in items),
                simultaneous_births=sum(len(x['arrivals']) > 1 for x in items),
                first_opportunity=sum(not x['earlier_contacts'] for x in items),
                simultaneous=sum(x['contacts_at_end'] > 1 for x in items),
                missed_contacts=sum(x['earlier_contacts'] for x in items),
                first_and_only=sum(not x['earlier_contacts'] and x['contacts_at_end'] == 1 for x in items),
                continuous=sum(x['always_available'] for x in items),
                shared_paths=sum(bool(x['common_ticks']) for x in items),
                alternative_available=sum(bool(x['common_ticks']) and x['always_available'] for x in items),
                max_wait=max((x['wait_to_first'] for x in items), default=None),
                median_wait=median(x['wait_to_first'] for x in items) if items else None,
                ways={str(i): sum(v == i for x in items for v in x['return_choices']) for i in range(1, 5)})


def compute(record):
    spans, members = h.verify(record, record.types)
    results = list(gaps(record, spans, members))
    groups = {}
    for key, new in [('entry', False), ('new', True)]:
        sub = [x for x in results if x['new'] == new]
        end = [s for s in spans.values() if (s[0][0] > h.START) == new]
        groups[key] = dict(total=describe(sub),
                           long=describe([x for x in sub if x['gap'] >= 305]),
                           equal=describe([x for x in sub if x['equal']]),
                           different=describe([x for x in sub if not x['equal']]),
                           over_lifetime=describe([x for x in sub if x['gap'] > 511]),
                           terminal_absences=sum(s[-1][1] <= h.STOP for s in end),
                           still_present=sum(s[-1][1] > h.STOP for s in end))
        check(len(sub) == (532 if new else 61), 'total gap count')
    longest = max(x['gap'] for x in results)
    check(longest == 7686, 'longest gap')
    return dict(groups=groups, longest=[x for x in results if x['gap'] == longest],
                intervals_sha256=w_digest(results),
                plan_sha256=h.w.digest((HERE/'AMPLITUDE.md').read_bytes()))


def w_digest(results):
    return h.w.digest(json.dumps(results, sort_keys=True, separators=(',', ':')).encode())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    file = HERE/'distance.json'
    result = compute(h.load(args.work, args.observations))
    raw = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with file.open('xb') as f:
            f.write(raw)
    check(raw == file.read_bytes(), 'different distances')
    print(result['longest'])
