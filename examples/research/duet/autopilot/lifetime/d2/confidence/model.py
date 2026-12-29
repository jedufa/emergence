"""Finite conditional preferences. All selection compares integer numerators."""
from itertools import product
from fractions import Fraction


def choices(k):
    return tuple(range(-k, 0)) + tuple(range(1, k + 1))


def counter(k):
    """Increment strength after a gain. At strength one a loss reverses."""
    return tuple(z for i in range(1, k + 1)
                 for z in (i - 1 if i > 1 else -1, min(i + 1, k)))


def collapse(table):
    return tuple(1 if n > 0 else -1 for n in table)


def signed_total(table, length=32, d=8, f=1):
    """Work in target coordinates. Initial mass 2, multiplied by 2d per turn."""
    k = len(table) // 2
    labels = choices(k)
    index = {x: j for j, x in enumerate(labels)}
    rows = []
    for w in labels:
        a = 1 if w > 0 else -1
        g = d - f if a > 0 else f
        i = 2 * (abs(w) - 1)
        rows.append((index[w], index[a * table[i]], index[a * table[i + 1]], d - g, g))
    p = [int(abs(w) == 1) for w in labels]
    net = 0
    for phase in range(3):
        if phase:
            p.reverse()
        for _ in range(length):
            q = [d * x for x in p]  # rests
            net *= 2 * d
            for i, loss, gain, l, g in rows:
                mass = p[i]
                q[loss] += l * mass
                q[gain] += g * mass
                net += mass * (12 * g - 9 * d)
            p = q
    return net, sum(p)


def binary(code):
    a, t = divmod(code, 256)

    def act(s, x):
        return (a >> (2 * s + int(x > 0))) & 1

    def write(s, x, g):
        return (t >> (4 * s + 2 * int(x > 0) + g)) & 1

    return 0, act, write


def signed(table):
    def act(w, x):
        return int(w * x > 0)

    def write(w, x, g):
        if w * x < 0:
            return w
        return (1 if w > 0 else -1) * table[2 * (abs(w) - 1) + g]

    return 1, act, write


def rows(machine, length, d, f):
    """Compile the full process in fixed coordinates, including rest feedback."""
    start, act, write = machine
    if length <= 0 or not 0 <= f <= d or d <= 0:
        raise ValueError('invalid phase length or noise probability')
    pending = [start]
    edges = {}
    while pending:
        state = pending.pop()
        if state in edges:
            continue
        by_target = {}
        for target in (-1, 1):
            branches = []
            for x in (-1, 1):
                take = act(state, x)
                hit = int(take == (x == target))
                for flip, weight in ((0, d - f), (1, f)):
                    good = int(x == target) ^ flip
                    delta = -1 + take * (12 * good - 7)
                    new = write(state, x, int(delta > 0))
                    pending.append(new)
                    branches.append((new, weight, delta, hit))
            by_target[target] = branches
        edges[state] = by_target
    return edges


def evaluate(machine, length=32, d=8, f=1):
    """Track both starting targets and all physically possible action paths."""
    edges = rows(machine, length, d, f)
    p = {(target, machine[0]): 1 for target in (-1, 1)}
    net = den = 0
    correct, early = [], []
    for phase in range(3):
        count = first = 0
        for t in range(length):
            q = {}
            net *= 2 * d
            count *= 2 * d
            first *= 2 * d
            for (target, state), mass in p.items():
                for new, weight, delta, hit in edges[state][target]:
                    n = weight * mass
                    key = target, new
                    q[key] = q.get(key, 0) + n
                    net += n * delta
                    count += n * hit
                    if t < 16:
                        first += n * hit
            p = q
        den = sum(p.values())
        correct.append(Fraction(count, den * length))
        early.append(Fraction(first, den * min(16, length)))
        p = {(-target, state): n for (target, state), n in p.items()}
    return Fraction(net, den), correct, early


def best(candidates, objective):
    top, winner, ties, count = None, None, 0, 0
    for candidate in candidates:
        count += 1
        score = objective(candidate)
        if top is None or score > top:
            top, winner, ties = score, candidate, 1
        elif score == top:
            ties += 1
    return winner, top, ties, count


def select():
    winners, evidence = {}, {}
    for k in (1, 2, 3):
        table, top, ties, count = best(product(choices(k), repeat=2 * k),
                                       lambda values: signed_total(values)[0])
        score = Fraction(top, 2 * 16**96)
        if score != evaluate(signed(table))[0] or count != (2 * k)**(2 * k):
            raise ValueError('signed selection mismatch')
        label = f'k{k}'
        winners[label] = list(table)
        evidence[label] = dict(tables=count, ties=ties, exact=str(score))
    code, score, ties, count = best(range(4096), lambda a: evaluate(binary(a))[0])
    evidence['binary'] = dict(tables=count, ties=ties, exact=str(score), code=code)
    return winners, evidence
