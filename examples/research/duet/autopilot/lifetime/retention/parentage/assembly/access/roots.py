"""Follow ordinary donations back to the physical strand slots present at entry."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

from .....inheritance.native import SOURCE
from . import run as access

check = access.check


def ordered(x, y):
    return (x, y) if x <= y else (y, x)


def trace(data, passing):
    """Expand passing sequences to labelled slots. Follow only factual donations."""
    first = data['first_child']
    roots, owners = {}, defaultdict(list)
    for uid, a, b in data['entry']:
        check(0 < uid < first and uid not in roots, 'entry identity')
        roots[uid] = (2*uid, 2*uid+1)
        owners[a].append(2*uid)
        owners[b].append(2*uid+1)
    compatible = {ordered(i, j) for a, b in passing for i, j in product(owners[a], owners[b])
                  if i//2 != j//2}
    available, hits = set(), {}
    contacts = ways = 0
    for uid, (x, y) in enumerate(data['donors'], first):
        a, b = x//2, y//2
        check(a != b and a in roots and b in roots, 'unknown parent or self-contact')
        # Preserve multiplicity even when a parent now carries a root twice.
        choices = [ordered(i, j) for i, j in product(roots[a], roots[b]) if i//2 != j//2]
        available.update(choices)
        n = sum(p in compatible for p in choices)
        ways += n
        contacts += n > 0
        roots[uid] = (roots[a][x%2], roots[b][y%2])
        pair = ordered(*roots[uid])
        if pair in compatible:
            hits[uid] = pair

    def backward(token):
        while token//2 >= first:
            uid, side = divmod(token, 2)
            token = data['donors'][uid-first][side]
        return token

    end = data['last']
    check(len(set(end)) == len(end) and all(u in roots for u in end), 'endpoint identity')
    for uid in set(end) | set(hits):
        check((backward(2*uid), backward(2*uid+1)) == roots[uid], 'backward donation drift')
    remaining = {i for uid in end for i in roots[uid]}
    matched = {i for pair in hits.values() for i in pair}
    counts = dict(compatible=len(compatible), slots=len({i for pair in compatible for i in pair}),
                  available=len(available), reachable=len(compatible & available),
                  contacts=contacts, ways=ways, hits=len(hits), hit_pairs=len(set(hits.values())),
                  endpoint=len(end), remaining=len(remaining), retained=len(matched & remaining),
                  carriers=sum(any(i in matched for i in roots[u]) for u in end),
                  copies=sum(i in matched for u in end for i in roots[u]))
    return counts, list(hits)


def verify(work):
    groups = {}
    report = access.run(work, groups=groups)
    check(groups['ordinary'] <= groups['entry'], 'ordinary hit outside entry sequence set')
    counts, ids = trace(json.loads(SOURCE.read_bytes()), groups['entry'])
    check(ids == [row['child'] for row in report['recorded']], 'recorded hits differ')
    ordinary = report['encounters']['ordinary']
    check(counts['compatible'] == report['entry']['successful_masks']
          and counts['contacts'] == ordinary['accessible']
          and counts['ways'] == ordinary['successful_masks'], 'label counts differ')
    check(counts == dict(compatible=322, slots=53, available=1373, reachable=2, contacts=14,
                         ways=23, hits=6, hit_pairs=1, endpoint=487, remaining=6, retained=1,
                         carriers=84, copies=127), 'historical slot counts differ')
    return counts


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    print(json.dumps(verify(cli.parse_args().work.resolve()), sort_keys=True))
