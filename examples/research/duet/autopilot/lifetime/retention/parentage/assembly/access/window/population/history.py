"""Reconcile occupied type intervals by two counts on the unchanged archive."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json

from .. import run as w
from .......transmission import analysis

check, START, STOP = w.check, w.START, w.STOP


@dataclass
class Record:
    archive: dict
    pairs: dict
    intervals: dict
    changes: list
    types: dict
    signatures: dict


def load(work, observations):
    meta, lines = w.observations(observations)
    window = json.loads((w.HERE/'results.json').read_bytes())
    check(meta == window['native'], 'clock drift')
    data, forms = w.a.report(w.validate_work(work))
    check(w.a.aggregate(data) == json.loads((w.a.HERE/'summary.json').read_bytes()),
          'changed assembly inputs')
    archive = json.loads(w.SOURCE.read_bytes())
    pairs = {u: (l, r) for u, l, r in archive['entry']}
    entry = set(pairs)
    born = defaultdict(list)
    for u, donors in enumerate(archive['donors'], archive['first_child']):
        pair = tuple(pairs[s//2][s%2] for s in donors)
        check(forms[u].donors == tuple(donors) and forms[u].pair == pair, 'frozen donor drift')
        pairs[u] = pair
        born[forms[u].tick].append(u)
    changes, _, _ = w.timeline(entry, born, lines)
    intervals, active = {}, set()
    for t, (added, removed, size) in enumerate(changes, START):
        for u in removed:
            active.remove(u)
            lo, hi = intervals[u]
            check(lo < t and hi == STOP+1, 'empty life or repeated death')
            intervals[u] = lo, t
        for u in added:
            check(u not in intervals, 'duplicate birth')
            intervals[u] = t, STOP+1
            active.add(u)
        check(len(active) == size, 'population size')
    check(active == set(archive['last']) and len(intervals) == 44258 and len(changes) == 14401,
          'endpoint or coverage')
    types = {u: w.a.canonical(pair) for u, pair in pairs.items()}
    mapping = {k: analysis.signature(*k, archive['gain']) for k in set(types.values())}
    check(archive['gain'] == 96 and all(len(x) == 96 for x in mapping.values()), 'short panel')
    signatures = {u: mapping[k] for u, k in types.items()}
    for tokens, expected in ((types, (484, 780, 696, 19)), (signatures, (443, 678, 557, 19))):
        initial, arrivals, final = ({tokens[u] for u in group} for group in
                                    (entry, set(pairs)-entry, active))
        check((len(initial), len(arrivals), len(arrivals-initial), len(final)) == expected,
              'transmission census drift')
    return Record(archive, pairs, intervals, changes, types, signatures)


def union(spans):
    """Half-open intervals. Replacement at death is continuous."""
    out = []
    for lo, hi in sorted(spans):
        check(lo < hi, 'invalid life interval')
        if out and lo <= out[-1][1]:
            out[-1] = out[-1][0], max(hi, out[-1][1])
        else:
            out.append((lo, hi))
    return out


def chronology(tokens, changes):
    """Count all removals and additions before testing absence at a boundary."""
    current, episodes = Counter(), defaultdict(list)
    for t, (added, removed, size) in enumerate(changes, START):
        delta = Counter(tokens[u] for u in added)
        delta.subtract(tokens[u] for u in removed)
        for k, difference in delta.items():
            previous = current[k]
            current[k] += difference
            check(current[k] >= 0, 'unmatched death')
            if not previous and current[k]:
                episodes[k].append((t, STOP+1))
            if previous and not current[k]:
                episodes[k][-1] = episodes[k][-1][0], t
                del current[k]
        check(sum(current.values()) == size, 'clock count')
    return dict(episodes)


def verify(record, tokens):
    members = defaultdict(list)
    for uid, key in tokens.items():
        members[key].append(uid)
    expected = {key: union(record.intervals[u] for u in people)
                for key, people in members.items()}
    check(expected == chronology(tokens, record.changes), 'different population windows')
    return expected, members
