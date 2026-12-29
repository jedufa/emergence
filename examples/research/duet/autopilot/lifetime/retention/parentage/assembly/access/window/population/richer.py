"""Reclassify returns fixed by the short motor panel using every binary prefix through eight."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product, zip_longest
import json
from pathlib import Path

from . import history

HERE = Path(__file__).parent
PLAN = 'f0efbcbdd0124c0258dcc4576bc05282de89c631e6b1130f3327b496e8416ad2'
TIERS = ('same_pair', 'same_coefficients', 'panel_only', 'separated')
check = history.check


def sign(v):
    return int(v > 0) - int(v < 0)


def coefficients(pair):
    """Six rows, padding absent rows with zeros. Keep every expressed path and relative vote."""
    a, b = map(history.analysis.decode, pair)
    genes = [x+y for x, y in zip_longest(a, b, fillvalue=0)]
    check(len(genes) <= 90, 'width')
    genes.extend([0]*(90-len(genes)))
    rows = []
    for i in range(6):
        base = i*(i+9)
        links = tuple(sign(genes[base+9+2*j]) for j in range(i+1))
        votes = tuple(96*(genes[base+2+j]-genes[base+2]) for j in range(1, 7))
        rows.append((sign(genes[base]), links, votes))
    return tuple(rows)


def extend(rows, state, reading):
    return tuple(max(-1023, min(1023, drive*reading + sum(x*w for x, w in zip(state, links))))
                 for drive, links, _ in rows)


def motor(rows, state):
    return tuple(sum(sign(x)*row[2][k] for row, x in zip(rows, state, strict=True))
                 for k in range(6))


def panel(rows):
    """Prefixes share the same cold start. Layer four is in original transmission order."""
    states = [(0,)*len(rows)]
    layers = []
    for _ in range(8):
        states = [extend(rows, h, x) for h, x in product(states, (12, 84))]
        layers.append(tuple(motor(rows, h) for h in states))
    return tuple(layers)


def first_difference(x, y):
    return next((d for d, (a, b) in enumerate(zip(x, y, strict=True), 1) if a != b), None)


def bucket():
    counts = lambda: dict.fromkeys(TIERS, 0)
    return dict(events=0, newborns=0, distinct_pair_arrivals=0, best_match=counts(),
                comparisons=counts(), comparisons_for_new=counts(),
                event_counts={k: dict(all=0, mixed=0, none=0) for k in
                              ('pair', 'coefficients', 'panel', 'coefficients_given_new', 'panel_given_new')},
                first_difference=Counter(), first_difference_for_new=Counter(),
                last_match_excluded_for_new=Counter())


def classify(current, previous, probe, out):
    """Compare every distinct arrival with every strictly earlier pair for this response."""
    check(current and previous, 'empty return or history')
    out['events'] += 1
    out['distinct_pair_arrivals'] += len(current)
    best = []
    for p in current:
        rows, results = probe(p)
        lengths = []
        tiers = []
        for q in previous:
            other, prior = probe(q)
            depth = first_difference(results, prior)
            check(rows != other or depth is None, 'equal coefficients gave different scores')
            tier = 0 if p == q else 1 if rows == other else 2 if depth is None else 3
            tiers.append(tier)
            out['comparisons'][TIERS[tier]] += 1
            if p not in previous:
                out['comparisons_for_new'][TIERS[tier]] += 1
            if depth is not None:
                lengths.append(depth)
                out['first_difference'][str(depth)] += 1
                if p not in previous:
                    out['first_difference_for_new'][str(depth)] += 1
        best.append(min(tiers))
        out['best_match'][TIERS[best[-1]]] += 1
        if best[-1] == 3:
            # Smallest cumulative depth that rules out every previous candidate for p.
            out['last_match_excluded_for_new'][str(max(lengths))] += 1
    for i, key in enumerate(('pair', 'coefficients', 'panel')):
        kind = 'all' if max(best) <= i else 'none' if min(best) > i else 'mixed'
        out['event_counts'][key][kind] += 1
        if i and min(best) > 0:
            out['event_counts'][key+'_given_new'][kind] += 1


def arrivals(record, episodes, members):
    """Keep earlier appearances even during uninterrupted occupancy of the motor type."""
    for signature, spans in episodes.items():
        if len(spans) < 2:
            continue
        entry = 'present_at_entry' if spans[0][0] == history.START else 'absent_at_entry'
        returns = {lo for lo, _ in spans[1:]}
        born = defaultdict(list)
        for u in members[signature]:
            born[record.intervals[u][0]].append(record.types[u])
        check(returns <= set(born), 'return without arrival')
        seen = set()
        for tick, births in sorted(born.items()):
            if tick in returns:
                yield entry, signature, set(births), frozenset(seen), len(births)
            seen.update(births)


def compute(work, observations):
    plan = Path(history.__file__).parent/'RICHER.md'
    check(sha256(plan.read_bytes()).hexdigest() == PLAN, 'plan drift')
    record = history.load(work, observations)
    episodes, members = history.verify(record, record.signatures)
    short = {}
    for u, pair in record.types.items():
        check(short.setdefault(pair, record.signatures[u]) == record.signatures[u], 'conflicting panel')

    @lru_cache(maxsize=None)
    def probe(pair):
        rows = coefficients(pair)
        results = panel(rows)
        check(tuple(x for values in results[3] for x in values) == short[pair], 'four-reading panel')
        return rows, results

    groups = {k: bucket() for k in ('all', 'present_at_entry', 'absent_at_entry')}
    for group, signature, current, previous, newborns in arrivals(record, episodes, members):
        check(all(short[p] == signature for p in current | previous), 'wrong return class')
        for key in ('all', group):
            classify(current, previous, probe, groups[key])
            groups[key]['newborns'] += newborns
    all_rows = groups['all']
    check(all_rows['events'] == sum(len(v)-1 for v in episodes.values()), 'return count')
    new = all_rows['event_counts']['panel_given_new']
    count = probe.cache_info().currsize
    probe.cache_clear()
    return dict(plan_sha256=PLAN, short_response_types=len(episodes), tested_pairs=count,
                histories=sum(2**i for i in range(1, 9)), groups=groups,
                all_new_with_richer_match=new['all'] > 0,
                all_new_with_no_richer_match=new['none'] > 0,
                new_panel_only=all_rows['best_match']['panel_only'] > 0)


def render(work, observations):
    return (json.dumps(compute(work, observations), indent=2, sort_keys=True)+'\n').encode()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    args = cli.parse_args()
    check(render(args.work, args.observations) == (HERE/'richer.json').read_bytes(), 'richer panel drift')
    print('All historical return classifications reproduced.')
