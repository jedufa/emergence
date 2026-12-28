"""Independent strand transmission and zero-state motor panel reconstruction."""
from itertools import product
from functools import lru_cache

from ..ecology import run as e
from .native import check


def decode(token):
    check(token.startswith('s') and set(token[1:]) <= set('0123456'), 'invalid base')
    check(len(token)-1 in e.late.p.OFFSETS[:7], 'strand length')
    return tuple(int(c)-3 for c in token[1:])


@lru_cache(maxsize=4096)
def signature(left, right, gain):
    a, b = decode(left), decode(right)
    size = max(len(a), len(b))
    width = e.late.p.OFFSETS.index(size)
    genes = [sum(x[k] for x in (a, b) if k < len(x)) for k in range(size)]
    result = []
    for readings in product((12, 84), repeat=4):
        h = [0]*width
        for energy in readings:
            h = e.next_hidden(genes, h, energy)
        for motor in range(1, 7):
            result.append(gain * sum(e.sign(x)*(genes[k+2+motor]-genes[k+2])
                                      for x, k in zip(h, e.late.p.OFFSETS)))
    return tuple(result)


def compress(flow, expected, final):
    """Match both native donors to each original label before dropping duplication."""
    registry, roots, all_labels, seen = [], {}, {}, set()
    entrants, births, last = [], [], []
    gain = None
    for line in flow.decode('ascii').splitlines():
        tag, *items = line.split()
        if tag == 'G':
            number, l, r, value, *panel = items
            check(int(number) == len(registry) and (l, r) not in seen, 'pair registry')
            check(gain in (None, int(value)), 'gain drift')
            gain = int(value)
            check(signature(l, r, gain) == tuple(map(int, panel)), 'native signature mismatch')
            registry.append((l, r))
            seen.add((l, r))
        elif tag == 'E':
            uid, key = map(int, items)
            check(not births and not last and uid not in all_labels, 'entry order')
            entrants.append([uid, *registry[key]])
            all_labels[uid] = (2*uid, 2*uid+1)
            roots.update(zip(all_labels[uid], registry[key]))
        elif tag == 'B':
            uid, pa, pb, bits, key, left, right = map(int, items)
            check(not last and uid not in all_labels and pa != pb and 0 <= bits < 4, 'birth')
            check((left, right) == (all_labels[pa][bits & 1], all_labels[pb][bits >> 1]), 'label drift')
            check((roots[left], roots[right]) == registry[key], 'donated bases')
            all_labels[uid] = (left, right)
            births.append([2*pa+(bits & 1), 2*pb+(bits >> 1)])
            check(uid == expected+len(births)-1, 'nonconsecutive births')
        else:
            check(tag == 'L', 'unknown native record')
            uid, left, right = map(int, items)
            check((left, right) == all_labels[uid], 'final label mismatch')
            last.append(uid)
    check(len(last) == final and len(set(last)) == final, 'last cohort size')
    return dict(gain=gain, entry=entrants, first_child=expected, donors=births, last=last)


def recount(data, row, final):
    seed = int(row['seed'])
    gain = data['gain']
    check(len(data['entry']) == int(row['active']) and len(data['last']) == final and
          len(data['donors']) == int(row['normal_births']), 'cohort sizes')
    start = data['first_child']
    check(start == 257+int(row['births']), 'birth index')
    check(gain == (96 if data['entry'] else None), 'gain')
    labels, roots, pairs, responses = {}, {}, {}, {}

    def add(uid, x, y):
        check(uid not in labels and uid > 0, 'identity reuse')
        labels[uid] = x, y
        pairs[uid] = tuple(sorted((roots[x], roots[y])))
        responses[uid] = signature(*pairs[uid], gain)

    for uid, l, r in data['entry']:
        check(uid < start, 'late entrant')
        roots[2*uid], roots[2*uid+1] = l, r
        add(uid, 2*uid, 2*uid+1)
    entry = set(labels)
    original_pairs = set(pairs.values())
    original_responses = set(responses.values())
    example = None
    for uid, (x, y) in enumerate(data['donors'], start):
        a, b = x//2, y//2
        check(a != b and a in labels and b in labels, 'invalid donors')
        add(uid, labels[a][x % 2], labels[b][y % 2])
        if responses[uid] not in original_responses:
            check(pairs[uid] not in original_pairs, 'new response from identical pair')
            if example is None:
                example = dict(seed=seed, uid=uid, parents=[a, b], copies=labels[uid],
                               strands=tuple(roots[k] for k in labels[uid]), offsets=responses[uid])
    end = set(data['last'])
    check(end <= set(labels) and len(end) == final, 'unknown or duplicate final UID')
    rows = []
    for name, group in (('entry', entry), ('births', set(labels)-entry), ('last', end)):
        physical = {x for uid in group for x in labels[uid]}
        genotypes = {pairs[x] for x in group}
        output = {responses[x] for x in group}
        rows.append(dict(seed=seed, survived=int(int(row['normal_active']) > 0), cohort=name,
                         members=len(group), entrants=len(group & entry),
                         entry_donors=len({k//2 for k in physical}), copies=len(physical),
                         nonempty_copies=sum(roots[k] != 's' for k in physical),
                         sequences=len({roots[k] for k in physical}), pairs=len(genotypes),
                         responses=len(output), new_pairs=len(genotypes-original_pairs),
                         new_responses=len(output-original_responses),
                         members_new_pair=sum(pairs[x] not in original_pairs for x in group),
                         members_new_response=sum(responses[x] not in original_responses for x in group)))
    return rows, example
