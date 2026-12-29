"""First passage on the constructed three-locus grid. No population dynamics."""
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import permutations, product

from . import accessibility as access
from .records import digest, require


SITES = (("sense", 0), ("loop", 9), ("motor", 7))
MOVES = tuple(product(range(3), (-1, 1)))
BUDGETS = (0, 1, 2, 3, 6, 12, 24, 48, 96, 192, 384, 768)
RULES = ("strict", "ties", "unselected")
START = access.ZERO


def _proposals(genome):
    strand = [0]*10
    for (_, site), value in zip(SITES, genome, strict=True):
        strand[site] = value
    for i, delta in MOVES:
        moved = access.oracle.modify([strand, []], 0, SITES[i][1], delta)
        yield tuple(moved[0][site] for _, site in SITES)


def _shortest(scores, proposals, goals):
    # Each successful genome must change all three loci. Check every
    # three-attempt sequence including the sign and ordering of edits.
    require(all(all(g) for g in goals), "a solution leaves a locus at zero")
    orders = Counter()
    nearest = set()
    for attempts in product(range(len(MOVES)), repeat=3):
        path = [START]
        for i in attempts:
            path.append(proposals[path[-1]][i])
        if path[-1] in goals:
            require([scores[g] for g in path] == [5, 5, 5, 6], "unexpected precursor scores")
            nearest.add(path[-1])
            orders[tuple(SITES[MOVES[i][0]][0] for i in attempts)] += 1
    require(set(orders) == set(permutations(k for k, _ in SITES)), "missing neutral ordering")
    return dict(attempts=3, solutions=sorted(nearest), sequences=sum(orders.values()),
                scores=[5, 5, 5, 6], neutral_loci_required=2,
                by_order=[dict(neutral=list(order[:2]), improving=order[2], sequences=count)
                          for order, count in sorted(orders.items())])


def _reachable(scores, proposals, goals, rule):
    """Keep multiplicities, including every rejected or clamped self-loop."""
    graph = {}
    queue = deque([START])
    seen = {START}
    while queue:
        g = queue.popleft()
        row = graph[g] = Counter()
        for h in proposals[g]:
            if (rule == "strict" and scores[h] <= scores[g]
                    or rule == "ties" and scores[h] < scores[g]):
                h = g
            row[h] += 1
            if h not in seen:
                seen.add(h)
                if h not in goals:
                    queue.append(h)
    # Every nonterminal transition on this grid is reversible. Hence a
    # reachable absorbing edge is reached almost surely on a finite graph.
    require(all(graph[h][g] == weight for g, row in graph.items()
                for h, weight in row.items() if h in graph), "asymmetric transient transitions")
    return graph, len(seen & goals)


def _curve(graph):
    live = {START: 1}
    hits = first = 0
    samples = []
    for k in range(BUDGETS[-1]+1):
        if k in BUDGETS:
            total = len(MOVES)**k
            require(hits + sum(live.values()) == total, "attempt sequence mass changed")
            samples.append(dict(attempts=k, first_hit_sequences=str(first),
                                solved_sequences=str(hits), sequences=str(total),
                                probability=hits/total))
        if k == BUDGETS[-1]:
            break
        following = defaultdict(int)
        first = 0
        for g, count in live.items():
            for h, weight in graph[g].items():
                if h in graph:
                    following[h] += count*weight
                else:
                    first += count*weight
        # A first hit before k has six possible unused next draws.
        hits = len(MOVES)*hits + first
        live = following
    return samples


def _expected(graph):
    """Solve (6I - Q)t = 6, where Q counts transient moves. Check all rows."""
    size = len(MOVES)
    matrix = {}
    for g, row in graph.items():
        matrix[g] = {h: Fraction(-n) for h, n in row.items() if h in graph and h != g}
        matrix[g][g] = Fraction(size - row[g])
    rhs = dict.fromkeys(graph, Fraction(size))
    stack = []
    while matrix:
        # Sparse elimination. Fewest neighbors first limits fill-in.
        pivot = min(matrix, key=lambda g: (len(matrix[g]), g))
        row = matrix.pop(pivot)
        diagonal = row.pop(pivot)
        require(diagonal > 0, "singular passage-time equations")
        stack.append((pivot, diagonal, row))
        for g in row:
            other = matrix[g]
            scale = other.pop(pivot) / diagonal
            rhs[g] -= scale*rhs[pivot]
            for h, coeff in row.items():
                other[h] = other.get(h, 0) - scale*coeff
    times = {}
    for g, diagonal, row in reversed(stack):
        times[g] = (rhs[g] - sum(coeff*times[h] for h, coeff in row.items())) / diagonal
    for g, row in graph.items():
        after = sum(n*times[h] for h, n in row.items() if h in graph)
        require(size*times[g] == size + after, "incorrect mean first-hit time")
    return times[START]


def build():
    grid = {g: access._constructed(g) for g in product(range(-3, 4), repeat=3)}
    scores = {g: x["correct"] for g, x in grid.items()}
    goals = {g for g, x in grid.items() if x["solves"]}
    proposals = {g: tuple(_proposals(g)) for g in grid}
    require(scores[START] == 5 and all(scores[g] == 5 for g in proposals[START]),
            "zero-row neighborhood changed")
    require(goals and goals == {g for g in scores if scores[g] == 6}, "readout goal changed")
    shortest = _shortest(scores, proposals, goals)
    rules = {}
    for rule in RULES:
        graph, reachable = _reachable(scores, proposals, goals, rule)
        curve = _curve(graph)
        expected = _expected(graph) if reachable else None
        require(int(curve[3]["solved_sequences"]) == (0 if rule == "strict" else shortest["sequences"]),
                "shortest paths disagree with first-hit counts")
        rules[rule] = dict(reachable_nonterminal=len(graph), reachable_solutions=reachable,
                           eventual_probability=int(bool(reachable)), curve=curve,
                           expected_attempts=float(expected) if reachable else None,
                           expected_exact=str(expected) if reachable else None)
    return dict(schema="eimf.selection.v1", states=len(grid), start=START,
                landscape_sha256=digest(list(grid.values())), solutions=len(goals),
                moves=[dict(locus=SITES[i][0], site=SITES[i][1], delta=d) for i, d in MOVES],
                shortest=shortest, rules=rules, execution_authority=False,
                scope="One constructed row. Six equiprobable signed attempts with replacement. "
                      "Native search, survival, competition and inheritance remain unassessed.")


def markdown(result):
    lines = ["## Route C on the constructed grid", "", result["scope"], "",
             f"{result['solutions']} of {result['states']} states solve all six choices. "
             f"From zero, {result['shortest']['sequences']} three-attempt sequences succeed. "
             "Any two loci can change neutrally at 5/6 before the third improves the score.", "",
             "The table gives the probability of reaching 6/6 by each attempt budget. "
             "Rejected and clamped attempts consume one draw. Success is absorbing.", "",
             "| Attempts | Strict improvement | Accept ties | Accept all |",
             "|---:|---:|---:|---:|"]
    rules = result["rules"]
    for rows in zip(*(rules[k]["curve"] for k in RULES), strict=True):
        cells = [f"{x['probability']:.6%}" for x in rows]
        lines.append(f"| {rows[0]['attempts']} | " + " | ".join(cells) + " |")
    means = [rules[k]["expected_attempts"] for k in RULES]
    cells = ["unreachable" if x is None else f"{x:.3f}" for x in means]
    lines += ["| Mean attempts to first success | " + " | ".join(cells) + " |", "",
              "Under strict improvement all six initial proposals are rejected."]
    return "\n".join(lines)
