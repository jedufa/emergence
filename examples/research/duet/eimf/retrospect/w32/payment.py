"""A human-readable W32 rule and an exhaustive single-scent intervention.

This deliberately selected example is exploratory. The two-number rule is
checked directly against the six archived rows AND the minimum decoder.
"""
from collections import Counter
from itertools import combinations

from ...records import require
from . import discover, minimum, reduction as r


ORIGIN, UID = 1782943142, 168477
SCENTS = (24, 40, 56, 72)


def lift(state):
    """Recover all six rows on this individual's reachable offer boundaries."""
    c, e = state
    p = 48 - 36*r._sign(c)
    return -p, c+p, c, p, e, p


def offer(state, x, target):
    """Predict an equal-scent offer followed by its earned payment."""
    require(x in SCENTS and target in (0, 5), 'outside the example alphabet')
    c, e = state
    p = 48 - 36*r._sign(c)
    action = 5 if x > p and e > 0 else 0
    payment = 84 if action == target else 12
    u = c + p - x
    offered = r._clip(u - r._clip(u - e))
    return action, (x-payment, r._clip(p-payment-offered))


def _graph(rule):
    case = rule.case
    require(rule.coordinates == (2, 4) and tuple(case[4]) == tuple((x, x) for x in SCENTS),
            'wrong projection or cue family')
    paths, actions, edges = {}, {}, {}
    for i, h in enumerate(case[3]):
        key = rule.project(h)
        require(key[0] == 0 and lift(key) == tuple(h), 'initial raw state mismatch')
        paths.setdefault(key, str(i))
    todo = list(paths)
    for state in todo:
        require(len(todo) <= minimum.CAP, 'incomplete example graph')
        row, targets = [], []
        for digit in range(8):
            cue, target = digit//2, 5*(digit % 2)
            a, new = offer(state, SCENTS[cue], target)
            require(rule.offer(state, cue, target) == (a, new), 'minimum decoder mismatch')
            require(r._raw_offer(case, lift(state), cue, target) == (a, lift(new)),
                    'six-row transition mismatch')
            require(new[0] != 0, 'unexpected neutral return')
            row.append(a)
            targets.append(new)
            if new not in paths:
                paths[new] = paths[state] + str(digit)
                todo.append(new)
        actions[state], edges[state] = tuple(row), tuple(targets)
    return paths, actions, edges


def _index(rows):
    groups = {}
    return {k: groups.setdefault(v, len(groups)) for k, v in rows.items()}


def _levels(actions, edges):
    """Level d-1 groups states agreeing on all action words through length d."""
    levels = [_index(actions)]
    while True:
        old = levels[-1]
        new = _index({k: (old[k], *(old[q] for q in targets)) for k, targets in edges.items()})
        # Refinement never merges blocks. Stable cardinality proves a fixed point.
        if len(set(new.values())) == len(set(old.values())):
            return levels
        levels.append(new)


def _delay(levels, a, b):
    return next((d for d, group in enumerate(levels, 1) if group[a] != group[b]), None)


def _suffix(actions, edges, levels, a, b):
    delay = _delay(levels, a, b)
    require(delay is not None, 'future-equivalent pair')
    digits = ''
    for depth in range(delay-1, 0, -1):
        left, right = edges[a], edges[b]
        group = levels[depth-1]
        digit = next(i for i in range(8) if group[left[i]] != group[right[i]])
        require(actions[a][digit] == actions[b][digit], 'earlier divergence')
        digits += str(digit)
        a, b = left[digit], right[digit]
    digit = next(i for i in range(8) if actions[a][i] != actions[b][i])
    return dict(word=digits+str(digit), offers=delay, before=[list(a), list(b)],
                winners=[actions[a][digit], actions[b][digit]])


def build(file):
    rule = minimum.evaluator(file, ORIGIN, UID)
    paths, actions, edges = _graph(rule)
    levels = _levels(actions, edges)
    delays = Counter()
    best = None
    tested = equivalent = 0
    for state, path in paths.items():
        if state[0] == 0:  # Analyze the post-payment regime separately from the four starts.
            continue
        for bit in (0, 1):
            for i, j in combinations(range(bit, 8, 2), 2):
                tested += 1
                require(actions[state][i] == actions[state][j], 'post-payment immediate difference')
                a, b = edges[state][i], edges[state][j]
                delay = _delay(levels, a, b)
                if delay is None:
                    equivalent += 1
                    continue
                delays[delay] += 1
                candidate = (delay, len(path), path, i, j, state, a, b)
                if best is None or candidate < best:
                    best = candidate
    require(best is not None and sum(delays.values()) + equivalent == tested, 'incomplete contrast ledger')
    _, _, path, i, j, state, a, b = best
    suffix = _suffix(actions, edges, levels, a, b)
    winner, target = actions[state][i], 5*(i % 2)
    witness = dict(prefix=path, before=list(state), edits=[i, j], scents=[SCENTS[i//2], SCENTS[j//2]],
                   target=target, winner=winner, payment=84 if winner == target else 12,
                   after=[list(a), list(b)], suffix=suffix)
    return dict(backend='cpu', catalog_sha256=discover.REFERENCE, origin=ORIGIN, uid=UID,
                scope='One selected W32 controller. All reachable post-payment keys, both targets, '
                      'all unordered pairs of different scents and all common finite futures. '
                      'Counts describe the graph, not historical exposure, utility or learning.',
                states=len(paths), transitions=sum(map(len, edges.values())),
                immediate_sensitive=sum(len(set(row)) > 1 for row in actions.values()),
                post_payment_states=sum(c != 0 for c, e in paths),
                classes=len(set(levels[-1].values())), contrasts=tested, equivalent=equivalent,
                earliest_future_offer={str(d): n for d, n in sorted(delays.items())},
                witness=witness)
