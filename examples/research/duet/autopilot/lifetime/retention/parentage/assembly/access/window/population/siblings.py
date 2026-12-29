"""Recorded offspring of siblings with and without entry motor responses."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from . import history as h
from ...... import run as retention

check, w = h.check, h.w
HERE = w.HERE/'population'
HORIZONS = 128, 256, 512
CUTOFF = h.STOP - max(HORIZONS)


@dataclass(frozen=True)
class Birth:
    family: tuple
    tick: int
    width: int
    signature: tuple
    new: bool
    new_pair: bool
    ways: int
    outcomes: dict | None


def chronological(record, work):
    """Count in event order from the second native log separately from the donor census."""
    first = record.archive['first_child']
    raw = (work/'alt.forms').read_bytes()
    check(w.digest(raw) == json.loads((w.a.HERE/'summary.json').read_bytes())['sha256'],
          'birth log drift')
    births, counts = {}, {}
    last, used = h.START, set()
    for line in raw.splitlines():
        child, time, a, _, b, *_ = line.split()
        u, t = int(child), int(time)
        if t <= h.START:
            continue
        if t > last:
            used.clear()
        parents = (int(a)//2, int(b)//2)
        check(u == first+len(births) and last <= t <= h.STOP and t == record.intervals[u][0],
              'child clock')
        births[u] = (t, parents)
        counts[u] = [0]*len(HORIZONS)
        for p in parents:
            lo, hi = record.intervals[p]
            check(p not in used and lo < t < hi and t-lo <= 511, 'parent identity, survival or age')
            used.add(p)
            if p >= first:
                age = t-births[p][0]
                for i, limit in enumerate(HORIZONS):
                    counts[p][i] += age <= limit
        last = t
    digest = w.digest(''.join(f'{t}\n' for t, _ in births.values()).encode())
    target = json.loads((retention.HERE/'activation/summary.json').read_bytes())['native']['births']
    check(digest == target and len(births) == len(record.archive['donors']), 'native birth clock')
    return births, counts, digest


def outcomes(start, end, times):
    """Completed birth is inclusive, removal exclusive. Retain early deaths."""
    check(h.START < start <= h.STOP and start < end <= h.STOP+1 and
          end-start <= 512, 'lifetime outside cap')
    check(all(start < t < end for t in times), 'child outside parent lifetime')
    if start > CUTOFF:
        return None
    result = {}
    for limit in HORIZONS:
        n = sum(t <= start+limit for t in times)
        result['children_'+str(limit)] = n
        result['parent_'+str(limit)] = int(n > 0)
        if limit < 512:
            result['alive_'+str(limit)] = int(start+limit < end)
    return result


@lru_cache(maxsize=4096)
def response(pair):
    """Check all four options, including unobserved ones, with a second sparse recurrence."""
    rows = retention.decode(pair)
    panel = []
    for readings in product((12, 84), repeat=4):
        state = (0,)*len(rows)
        for reading in readings:
            state = retention.update(rows, state, reading)
        scores, _, _ = retention.score(rows, state, [0]*7)
        panel.extend(v-scores[0] for v in scores[1:])
    check(tuple(panel) == h.analysis.signature(*pair, 96), 'motor panel disagreement')
    return tuple(panel)


def census(record, work):
    births, counts, digest = chronological(record, work)
    entry = [u for u, _, _ in record.archive['entry']]
    patterns = {response(record.types[u]) for u in entry}
    check(patterns == {record.signatures[u] for u in entry}, 'entry signature drift')
    intact = {record.types[u] for u in entry}
    first = record.archive['first_child']
    children = defaultdict(set)
    for u, (a, b) in enumerate(record.archive['donors'], first):
        parents = a//2, b//2
        check(parents == births[u][1] and parents[0] != parents[1], 'different parents')
        for p in parents:
            children[p].add(u)
    check(sum(map(len, children.values())) == 2*len(births), 'lost child edge')
    widths = {k: len(retention.decode(k)) for k in set(record.types.values())}
    rows = []
    for u, (a, b) in enumerate(record.archive['donors'], first):
        p, q = a//2, b//2
        options = list(product(record.pairs[p], record.pairs[q]))
        labels = [response(tuple(sorted(pair))) not in patterns for pair in options]
        chosen = 2*(a % 2) + b % 2
        pattern = record.signatures[u]
        new, new_pair = pattern not in patterns, record.types[u] not in intact
        check(len(labels) == 4 and options[chosen] == record.pairs[u] and
              response(record.types[u]) == pattern and labels[chosen] == new and (not new or new_pair),
              'donation or exposure drift')
        start, end = record.intervals[u]
        values = outcomes(start, end, [record.intervals[x][0] for x in children[u]])
        if values is not None:
            check([values['children_'+str(k)] for k in HORIZONS] == counts[u], 'offspring drift')
        rows.append(Birth(tuple(sorted((p, q))), start, widths[record.types[u]],
                          pattern, new, new_pair, sum(labels), values))
    check(len(rows) == 43746 and sum(x.new for x in rows) == 38093 and len(patterns) == 443
          and len({x.signature for x in rows if x.new}) == 557, 'panel coverage')
    return rows, digest


def coverage(rows):
    ways = Counter((x.ways, x.new) for x in rows)
    return dict(births=len(rows), new=sum(x.new for x in rows), entry=sum(not x.new for x in rows),
                new_pair=sum(x.new_pair for x in rows),
                options=[dict(ways=k, entry=ways[k, False], new=ways[k, True]) for k in range(5)])


def match(rows, width=True):
    full = defaultdict(lambda: ([], []))
    for x in rows:
        check(x.outcomes is not None, 'incomplete follow-up')
        full[x.family, x.width if width else None][x.new].append(x)
    return [(e, n) for e, n in full.values() if e and n]


def score(entry, new, key):
    """Sum over new-pattern siblings of own count minus stratum control mean."""
    own = sum(x.outcomes[key] for x in new)
    control = sum(x.outcomes[key] for x in entry)
    return own - Fraction(len(new)*control, len(entry))


def effect(groups, key='children_512'):
    n = sum(len(new) for _, new in groups)
    return sum(score(e, a, key) for e, a in groups)/n if n else None


def fraction(value):
    return None if value is None else str(value)


def signs(values):
    return dict(positive=sum(x > 0 for x in values), zero=sum(x == 0 for x in values),
                negative=sum(x < 0 for x in values))


def endpoint(groups, key):
    diff = effect(groups, key)
    if diff is None:
        return None

    def totals(side):
        data = [x.outcomes[key] for g in groups for x in g[side]]
        return dict(total=sum(data), zero=data.count(0))

    n = sum(len(a) for _, a in groups)
    own, other = totals(1), totals(0)
    mean = Fraction(own['total'], n)
    return dict(new=own, entry=other, new_mean=str(mean), weighted_entry_mean=str(mean-diff),
                difference=str(diff), strata=signs([score(e, a, key) for e, a in groups]))


def order(groups):
    """Split every discordant pair, giving a new sibling unit total weight."""
    pairs = defaultdict(list)
    for e, n in groups:
        for x, y in product(n, e):
            label = 'new_first' if x.tick < y.tick else 'entry_first' if x.tick > y.tick else 'same_tick'
            diff = x.outcomes['children_512'] - y.outcomes['children_512']
            pairs[label].append((diff, Fraction(1, len(e))))
    total = sum(len(n) for _, n in groups)
    expected = effect(groups)
    result = {}
    summed = weight = Fraction()
    for label in ('new_first', 'entry_first', 'same_tick'):
        values = pairs[label]
        delta = sum(d*k for d, k in values)
        mass = sum(k for d, k in values)
        raw = [d for d, _ in values]
        result[label] = dict(pairs=len(values), signs=signs(raw), sum_difference=sum(raw),
                             mean=str(Fraction(sum(raw), len(raw))) if raw else None,
                             weight=str(mass), weighted_mean=str(delta/mass) if mass else None)
        summed += delta
        weight += mass
    check(weight == total and (not total or summed/total == expected), 'order decomposition')
    return result


def omissions(groups, family):
    """Drop a physical family across widths, or all matched births of a new signature."""
    # Controls in a partly retained stratum keep the same mean. If its
    # last new sibling is removed, also retire the stratum and all controls.
    loss = defaultdict(Fraction)
    removed, strata, controls = Counter(), Counter(), Counter()
    for e, n in groups:
        parts = defaultdict(list)
        for x in n:
            parts[x.family if family else x.signature].append(x)
        for key, subset in parts.items():
            loss[key] += score(e, subset, 'children_512')
            removed[key] += len(subset)
            if len(subset) == len(n):
                strata[key] += 1
                controls[key] += len(e)
    total = sum(removed.values())
    entry = sum(len(e) for e, _ in groups)
    numerator = sum(loss.values())
    check(not groups or numerator/total == effect(groups), 'omission accounting')
    diffs, sizes = [], []
    for key in loss:
        n = total-removed[key]
        sizes.append((len(groups)-strata[key], n, entry-controls[key]))
        if n:
            diffs.append((numerator-loss[key])/n)
    ranges = {k: [min(col), max(col)] for k, col in zip(('strata', 'new', 'entry'), zip(*sizes))}
    return dict(removed=len(loss), empty=len(loss)-len(diffs), remaining=ranges,
                signs=signs(diffs), minimum=fraction(min(diffs, default=None)),
                maximum=fraction(max(diffs, default=None)))


def comparison(rows, width=True, primary=False):
    groups = match(rows, width)
    families = defaultdict(list)
    for e, n in groups:
        check(all(0 < x.ways < 4 for x in e+n), 'impossible mixed opportunity')
        families[n[0].family].append((e, n))
    new = [x for _, n in groups for x in n]
    entry = [x for e, _ in groups for x in e]
    result = dict(eligible=coverage(rows), strata=len(groups), families=len(families),
                  new=len(new), entry=len(entry), new_responses=len({x.signature for x in new}),
                  entry_responses=len({x.signature for x in entry}),
                  children_512=endpoint(groups, 'children_512'), order=order(groups))
    if primary:
        for k in ('children_128', 'children_256', 'parent_128', 'parent_256', 'parent_512',
                  'alive_128', 'alive_256'):
            result[k] = endpoint(groups, k)
        by_family = [effect(g) for g in families.values()]
        result.update(equal_family=fraction(sum(by_family)/len(by_family) if by_family else None),
                      family_signs=signs(by_family), omit_family=omissions(groups, True),
                      omit_response=omissions(groups, False),
                      prediction=effect(groups) > 0 if groups else None)
    return result


def evaluate(record, work):
    rows, clock = census(record, work)
    eligible = [x for x in rows if x.outcomes is not None]
    late = [x for x in rows if x.outcomes is None]
    return dict(plan_sha256=w.digest((HERE/'SIBLINGS.md').read_bytes()),
                window_sha256=w.digest((w.HERE/'results.json').read_bytes()),
                birth_clock_sha256=clock, cutoff=CUTOFF, all_births=coverage(rows), late=coverage(late),
                primary=comparison(eligible, primary=True), any_width=comparison(eligible, width=False),
                both_pairs_new=comparison([x for x in eligible if x.new_pair]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='verified private birth records')
    cli.add_argument('--observations', type=Path, required=True, help='verified membership observer')
    cli.add_argument('--record', type=Path, help='write the aggregate to a fresh path')
    args = cli.parse_args()
    result = evaluate(h.load(args.work, args.observations), args.work)
    body = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(body)
    else:
        check(Path(__file__).with_suffix('.json').read_bytes() == body, 'sibling comparison drift')
    print('Verified sibling comparison across', result['all_births']['births'], 'births')
