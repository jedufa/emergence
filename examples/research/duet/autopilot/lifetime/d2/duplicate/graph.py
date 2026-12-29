"""Uniform single-entry proposals. An exact rejection includes its waiting time."""
from collections import Counter, deque
from fractions import Fraction
from itertools import product

VALUES = (-2, -1, 1, 2)
TABLES = tuple(product(VALUES, repeat=4))
SOURCE = (-1, 1, -1, 1)
TARGET = (-1, 2, 1, 2)
HORIZONS = (3, 12, 48, 192)


def changes(x, y):
    return tuple(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b)


def edits(x):
    for i, old in enumerate(x):
        for value in VALUES:
            if value != old:
                yield x[:i] + (value,) + x[i+1:]


NEIGHBORS = {x:tuple(edits(x)) for x in TABLES}
DOUBLE = tuple(x for x in TABLES if len(changes(SOURCE, x)) == 2)


def accepts(score, neutral):
    """Each outgoing edge has probability weight/96. Include rejections."""
    if neutral not in (0, 1, 8):
        raise ValueError('neutral weight in eighths')
    result = {}
    for x, neighbors in NEIGHBORS.items():
        edges = {y:8 if score[y] > score[x] else neutral for y in neighbors
                 if score[y] > score[x] or (neutral and score[y] == score[x])}
        edges[x] = 96-sum(edges.values())
        result[x] = edges
    return result


def distance(graph, root):
    """Minimum accepted changes and number of shortest paths."""
    dist, paths = {root:0}, Counter({root:1})
    work = deque([root])
    while work:
        x = work.popleft()
        for y in graph[x]:
            if y not in dist:
                dist[y] = dist[x]+1
                work.append(y)
            if dist[y] == dist[x]+1:
                paths[y] += paths[x]
    return dist, paths


def route(score, neutral):
    graph = accepts(score, neutral)
    reachable, ways = distance(graph, SOURCE)
    # First steps on a simple path must reach the target without returning to source.
    reverse = {x:[] for x in TABLES}
    for x, edges in graph.items():
        if x != SOURCE:
            for y in edges:
                reverse[y].append(x)
    remaining, _ = distance(reverse, TARGET)
    first = [x for x in graph[SOURCE] if x in remaining]
    shortest = [x for x in first if remaining[x]+1 == reachable[TARGET]]
    # Before the first gain, every accepted edit stays at the starting score.
    first_gain = [(x, y) for x in reachable if score[x] == score[SOURCE]
                  for y in graph[x] if score[y] > score[x] and y in remaining]
    best = max(map(score.get, reachable))
    winners = [x for x in reachable if score[x] == best]
    return dict(reachable=len(reachable), best=best, best_count=len(winners),
                best_steps=min(reachable[x] for x in winners), target_steps=reachable.get(TARGET),
                shortest_paths=ways[TARGET], first=first, shortest_first=shortest,
                first_gain_to_target=first_gain,
                improving_pairs_to_target=[x for x in DOUBLE
                                            if score[x] > score[SOURCE] and x in remaining])


def first_hits(graph, goals, horizons=HORIZONS):
    """Absorb success on arrival. Count the remaining probability mass exactly."""
    mass = {} if SOURCE in goals else {SOURCE:1}
    out = {}
    for step in range(1, max(horizons)+1):
        next_mass = Counter()
        for x, count in mass.items():
            for y, weight in graph[x].items():
                if weight and y not in goals:
                    next_mass[y] += count*weight
        mass = next_mass
        if step in horizons:
            out[step] = 1-Fraction(sum(mass.values()), 96**step)
    return out
