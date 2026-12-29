"""Deterministic binary classifiers. An output of zero counts as a miss."""
from functools import cache

from ..magnitude import separator
from ...reversal.census import check


def tree_fit(points, labels, depth):
    """Exact minimum leaves under the depth limit. Return None if no fit."""
    check(0 < len(points) == len(labels) <= 16 and set(labels) <= {-1, 1}
          and depth >= 0, 'tree input')
    positive = sum(1 << i for i, y in enumerate(labels) if y == 1)
    columns = []
    for row in zip(*points, strict=True):
        groups = {}
        for i, x in enumerate(row):
            groups[x] = groups.get(x, 0) | 1 << i
        columns.append(sorted(groups.items()))

    # An m-point subset never needs more than m-1 further splits on a path.
    @cache
    def search(mask, budget):
        if not (mask & positive):
            return 1, -1
        if mask & positive == mask:
            return 1, 1
        if not budget:
            return None
        best = None
        # Identical partitions have identical costs. Keep their first split.
        seen = set()
        for row, groups in enumerate(columns):
            left = 0
            previous = None
            for value, group in groups:
                if not (mask & group):
                    continue
                if left and left not in seen:
                    seen.add(left)
                    right = mask ^ left
                    a = search(left, min(budget, left.bit_count())-1)
                    if a is not None:
                        b = search(right, min(budget, right.bit_count())-1)
                        if b is not None:
                            leaves = a[0]+b[0]
                            if best is None or leaves < best[0]:
                                best = leaves, (row, previous+value, a[1], b[1])
                                if leaves == 2:  # Absolute minimum for a mixed subset.
                                    return best
                left |= mask & group
                previous = value
        return best

    solution = search((1 << len(points))-1, depth)
    search.cache_clear()
    return None if solution is None else solution[1]


def tree_size(root):
    """Return depth, leaves. A leaf has depth zero."""
    if isinstance(root, int):
        check(root in (-1, 1), 'invalid leaf')
        return 0, 1
    _, _, a, b = root
    da, la = tree_size(a)
    db, lb = tree_size(b)
    return 1+max(da, db), la+lb


def tree_vote(root, x):
    while not isinstance(root, int):
        row, twice_cutoff, left, right = root
        root = left if 2*x[row] <= twice_cutoff else right
    return root


def expand(x):
    return x + tuple(a*b for i, a in enumerate(x) for b in x[i:])


def nearest(examples, x):
    best = None
    for p, label in examples:
        distance = sum((a-b)**2 for a, b in zip(x, p, strict=True))
        if best is None or distance < best:
            best, vote = distance, label
        elif distance == best and label != vote:
            vote = 0
    check(best is not None, 'empty nearest-neighbor table')
    return vote


def fit(points, labels):
    tree = tree_fit(points, labels, 2)
    if tree is None:
        tree = tree_fit(points, labels, len(points)-1)
        check(tree is not None and tree_size(tree)[0] > 2, 'unexpected tree solution')
    rules = dict(tree=tree, nearest=tuple(zip(points, labels, strict=True)))
    # solve verifies every certificate with exact integers.
    kind, witness = separator.solve([expand(h) for h in points], labels)
    if kind == 'plane':
        rules['quadratic'] = witness
    for method, rule in rules.items():
        check(all(vote(method, rule, x) == y for x, y in zip(points, labels, strict=True)), 'fit error')
    return rules, (kind, witness)


def vote(method, rule, x):
    if method == 'tree':
        return tree_vote(rule, x)
    if method == 'quadratic':
        score = separator.evaluate(rule, expand(x))
        return int(score > 0) - int(score < 0)
    check(method == 'nearest', 'unknown decoder')
    return nearest(rule, x)
