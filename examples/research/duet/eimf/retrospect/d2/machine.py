"""Exact action rules on D2 food histories. States include the food grammar."""

from collections import deque
from functools import lru_cache
from hashlib import sha256


# Uppercase means the offered sign would pay. A refusal hides the outcome.
ALPHABET = "AabB."
STARTS = {"tracker": range(4), "taster": range(2)}
DOMAINS = ("free", "block")


def validate(word):
    if (type(word) is not int or not 0 <= word < 2**60
            or any((word >> i) & 7 in (2, 5) for i in range(0, 12, 3))):
        raise ValueError("expected a legal 60-bit D2 word")


def step(word, state, symbol):
    """Cold birth uses state 0. Only a gathered paying offer selects the high field."""
    bit = 3 * state + (1 if symbol == "." else 2 if symbol in "Bb" else 0)
    eat = word >> bit & 1
    return eat, word >> (12 + 4 * bit + 2 * (eat and symbol.isupper())) & 3


def _machine(spec):
    if isinstance(spec, str) and ":" in spec:
        name, start = spec.split(":", 1)
        if name not in STARTS or int(start) not in STARTS[name]:
            raise ValueError("expected tracker:0..3 or taster:0..1")

        def rule(state, symbol):
            if name == "tracker":
                if symbol == ".":
                    return 0, state ^ (state >> 1)
                eat = int(state & 1 == int(symbol in "Bb"))
                return eat, state ^ 3 if eat and symbol.islower() else state
            if symbol == ".":
                return 0, 2
            sign = int(symbol in "Bb")
            eat = int(state == 2 or state == sign)
            return eat, sign ^ int(symbol.islower()) if eat else state

        return int(start), rule
    word = int(spec, 0) if isinstance(spec, str) else spec
    validate(word)
    return 0, lambda s, x: step(word, s, x)


@lru_cache(maxsize=2)
def _language(domain):
    if domain not in DOMAINS:
        raise ValueError("expected free or block")
    # -1 is cold or immediately after a gap. 0 and 1 name the paying sign.
    return {c: [(i, p) for i, p in enumerate((0, 1, 0, 1, -1))
                if (c != -1 if p == -1 else domain == "free" or c in (-1, p))]
            for c in (-1, 0, 1)}


def canonical(spec, domain="free"):
    """Return a minimal reachable output graph with alphabet-ordered BFS labels."""
    start, move = _machine(spec)
    language = _language(domain)
    queue = [(start, -1)]
    index = {queue[0]: 0}
    graph = []
    for state, context in queue:
        row = []
        for i, pay in language[context]:
            action, dest = move(state, ALPHABET[i])
            # In free mode both paying signs permit the same future offers.
            key = dest, (0 if domain == "free" and pay != -1 else pay)
            if key not in index:
                index[key] = len(queue)
                queue.append(key)
            row.append((i, action, index[key]))
        graph.append(row)

    # First occurrence in BFS order numbers each equivalence class. Missing
    # symbols are structural, so states with different legal alphabets stay apart.
    groups = [0] * len(graph)
    while True:
        classes = {}
        refined = []
        for row in graph:
            edges = [255] * len(ALPHABET)
            for i, action, dest in row:
                edges[i] = 2 * groups[dest] + action
            refined.append(classes.setdefault(bytes(edges), len(classes)))
        if refined == groups:
            return tuple(classes)
        groups = refined


def identity(graph, domain):
    return sha256(b"d2.actions.v1/" + domain.encode() + b"/" + b"".join(graph)).hexdigest()


def formula(spec, domain="free"):
    """Readable deterministic recurrence. Each entry is [action, next state]."""
    graph = canonical(spec, domain)
    states = [{symbol: [edge & 1, edge >> 1]
               for symbol, edge in zip(ALPHABET, row) if edge != 255} for row in graph]
    return dict(domain=domain, rule_id=identity(graph, domain), start=0, states=states)


def compare(left, right, domain="free", budget=64):
    """Shortest separating input or a finite closed relation, independently of minimization."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    a, f = _machine(left)
    b, g = _machine(right)
    language = _language(domain)
    queue = deque([((a, b, -1), "")])
    seen = set()
    edges = 0
    while queue:
        key, prefix = queue.popleft()
        if key in seen:
            continue
        if len(seen) == budget:
            return dict(verdict="UNKNOWN", domain=domain, checked=len(seen), reason="budget")
        seen.add(key)
        a, b, context = key
        for i, pay in language[context]:
            symbol = ALPHABET[i]
            x, u = f(a, symbol)
            y, v = g(b, symbol)
            edges += 1
            if x != y:
                return dict(verdict="DIFFERENT", domain=domain, witness=prefix + symbol,
                            left_action=x, right_action=y, checked=len(seen))
            queue.append(((u, v, pay), prefix + symbol))
    return dict(verdict="MATCH", domain=domain, closure=sorted(seen), edges=edges)
