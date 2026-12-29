"""Separate physical strands from the graph of parents in a returning controller."""
import argparse
from collections import defaultdict, Counter
from itertools import product
import json
from pathlib import Path

from . import run as w

a, check = w.a, w.check


def ancestry(slot, archive):
    first = archive['first_child']
    path = [slot]
    while path[-1]//2 >= first:
        uid, side = divmod(path[-1], 2)
        donor = archive['donors'][uid-first][side]
        check(0 < donor//2 < uid, 'donor order')
        path.append(donor)
    return path


def holder(path, tick, arrival, departed):
    # The donor can remain alive. Follow the newest copy on the returning path.
    slot = next(s for s in path if arrival[s//2] <= tick)
    check(departed.get(slot//2, w.STOP+1) > tick, 'chain gap')
    return slot


def compute(work, observations):
    meta, lines = w.observations(observations)
    clock = json.loads((w.HERE/'results.json').read_bytes())
    check(meta == clock['native'], 'membership provenance')
    data, forms = a.report(w.validate_work(work))
    check(a.aggregate(data) == json.loads((a.HERE/'summary.json').read_bytes()), 'assembly drift')
    archive = json.loads(w.SOURCE.read_bytes())
    first = archive['first_child']
    known = json.loads((w.HERE.parent/'results.json').read_bytes())['recorded']
    hits = {x['child'] for x in known}
    check({u for u in range(first, len(forms)+1) if not forms[u].code} == hits, 'match drift')
    target = a.canonical(forms[a.UID].pair)
    entry = {u for u, _, _ in archive['entry']}
    born, given, family, shared, parents = defaultdict(list), Counter(), {}, {}, {}
    arrival = {u: w.START for u in entry}
    active = set(entry)
    for u in sorted(entry):
        family[u] = set()
    for u, slots in enumerate(archive['donors'], first):
        born[forms[u].tick].append(u)
        arrival[u] = forms[u].tick
        people = parents[u] = [s//2 for s in slots]
        family[u] = set(people).intersection(hits).union(*(family[p] for p in people))
        given.update(slots)
        check(tuple(slots) == forms[u].donors and tuple(forms[d//2].pair[d%2] for d in slots)
              == forms[u].pair, 'whole donation')
        ways = sum(a.canonical(pair) == target for pair in product(*(forms[p].pair for p in people)))
        if ways:
            shared[u] = ways
    check(len(shared) == 13, 'changed exact-focal access')
    departed, gap = {}, []
    changes = w.timeline(entry, born, lines)[0]
    for tick, (births, deaths, size) in enumerate(changes, w.START):
        if tick > w.START:
            check(all(set(parents[u]) <= active for u in births), 'unavailable donor')
            for u in deaths:
                active.remove(u)
                departed[u] = tick
            active.update(births)
        check(len(active) == size, 'live count')
        if not hits.intersection(active) and forms[min(hits)].tick <= tick < forms[max(hits)].tick:
            gap.append(tick)
    check(len(gap) == 56 and gap == list(range(59308, 59364)), 'earlier gap')
    check(active == set(archive['last']), 'endpoint identity')
    paths = {u: [ancestry(2*u+i, archive) for i in range(2)] for u in sorted(hits)}
    outcome, inherited, roots = [], {}, set()
    for u, sides in paths.items():
        previous = [{s//2 for s in path[1:]} & hits for path in sides]
        inherited[u] = previous
        roots.add(tuple(sorted(path[-1] for path in sides)))
        check(all(path[-1]//2 in entry for path in sides), 'unknown root')
        check(all(p <= family[u] for p in previous), 'physical path outside parent graph')
        outcome.append(dict(birth=arrival[u], death=departed[u], child=u, parents=parents[u],
                            lifetime=departed[u]-arrival[u], labelled_choices=shared[u],
                            parent_graph_prior_matches=sorted(family[u]),
                            physical_prior_matches=[sorted(p) for p in previous],
                            links_to_entry=[len(p)-1 for p in sides],
                            onward=[given[2*u+i] for i in (0, 1)],
                            later_matches_by_side=[
                                sorted(v for v, pair in paths.items() if v > u
                                       and any(2*u+i in path for path in pair)) for i in (0, 1)]))
    check(len(roots) == 1, 'different entry roots')
    final = max(hits)
    carriers = []
    for tick in gap:
        holders = [holder(p, tick, arrival, departed) for p in paths[final]]
        ids = [s//2 for s in holders]
        check(len(set(ids)) == 2 and hits.isdisjoint(ids) and
              tuple(forms[s//2].pair[s%2] for s in holders) == forms[final].pair,
              'invalid separated return')
        if not carriers or carriers[-1]['holders'] != ids:
            carriers.append(dict(first=tick, last=tick, holders=ids))
        carriers[-1]['last'] = tick
    check(carriers[-1]['holders'] == parents[final], 'last gap boundary')
    x, y = inherited[final]
    before = [u for u in shared if gap[0] < arrival[u] <= gap[-1]]
    return dict(matches=outcome, gap_carriers=carriers,
                whole_pair_offers_inside_gap=len(before),
                whole_pair_offers_at_return_tick=sum(arrival[u] == arrival[final] for u in shared),
                one_path=bool(x or y), both_paths=bool(x and y), same_prior_match=bool(x & y),
                possible_305=sum(r['lifetime'] >= 305 for r in outcome),
                reproduced=sum(sum(r['onward']) > 0 for r in outcome),
                plan_sha256=w.digest((w.HERE/'RETURN.md').read_bytes()),
                clock_sha256=w.digest((w.HERE/'results.json').read_bytes()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    path = w.HERE/'recovery.json'
    result = compute(args.work, args.observations)
    body = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with path.open('xb') as f:
            f.write(body)
    check(body == path.read_bytes(), 'different descent')
    print('Descent matches both records')
