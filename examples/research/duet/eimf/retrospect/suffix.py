"""Finite common-input searches over a detached W32 controller."""
from itertools import product

from ...autopilot.lifetime.reversal import native
from ..records import encode, integer, loads, require

DEPTH = 8
BUDGET = 300_000


def limits(depth, budget):
    integer(depth, 0, 64)
    integer(budget, 0, BUDGET)


def _decision(model, state):
    scores = model.score(state)
    return dict(state=list(state), scores=list(scores), winner=native.winner(scores))


def _fixed(model):
    """Minimize each winner-minus-rival difference over the full sign cube."""
    best = native.winner(model.base)
    margins = []
    for i, weights in enumerate(model.motor):
        if i != best:
            radius = sum(abs(a - b) for a, b in zip(model.motor[best], weights, strict=True))
            lower = model.base[best] - model.base[i] - radius
            # A tie loses to any earlier action.
            if lower < int(i < best):
                return None
            margins.append(dict(rival=i, minimum=lower))
    return dict(winner=best, lower_margins=margins)


def _walk(model, start, word, disabled=False):
    for x in word:
        start = model.step(start, x, disabled)
    return _decision(model, start)


def _witness(model, pair, word):
    trace = []
    states = pair
    for x in word:
        states = tuple(model.step(h, x, False) for h in states)
        trace.append([_decision(model, h) for h in states])
    final = [_decision(model, h) for h in states]
    sham = [_walk(model, tuple(loads(encode(h))), word) for h in pair]
    require(sham == final and final[0]["winner"] != final[1]["winner"], "invalid witness replay")
    disabled = [_walk(model, h, word, True) for h in pair]
    require(len(word) < model.n or disabled[0] == disabled[1], "acyclic retention")
    # Cross all differing coordinates, including the two unmodified states.
    choices = [sorted(set(values)) for values in zip(*pair, strict=True)]
    hybrids = [dict(initial=list(h), final=_walk(model, h, word)) for h in product(*choices)]
    sufficient = [i for i in range(model.n) if pair[0][i] != pair[1][i]
                  and all(row["final"]["winner"] == final[int(row["initial"][i] == pair[1][i])]["winner"]
                          for row in hybrids)]
    return dict(word=list(word), trace=trace, final=final, sham=sham, diagonal_disabled=disabled,
                shared_reset=_walk(model, (0,) * model.n, word),
                silenced=dict(scores=list(model.base), winner=native.winner(model.base)),
                hybrids=hybrids, sufficient_initial_rows=sufficient)


def _rules(model, pair, alphabet, patterns, horizon):
    """Check one-row parity rules only on sign patterns actually reached."""
    rules = []
    for i, links in enumerate(model.links):
        table = {}
        for (parity, signs), winner in patterns.items():
            key = parity, signs[i]
            if table.setdefault(key, winner) != winner:
                break
        else:
            rule = dict(row=i, outcomes=[dict(parity=p, sign=s, winner=w)
                                        for (p, s), w in sorted(table.items())])
            # Independent rows admit an affine expansion if no value can clip.
            if not any(links[:-1]):
                a, b = links[-1], model.sense[i]
                lo, hi = sorted(h[i] for h in pair)
                for _ in range(horizon):
                    bounds = [a*v + b*x for v in (lo, hi) for x in (alphabet[0], alphabet[-1])]
                    lo, hi = min(bounds), max(bounds)
                    if lo < -1023 or hi > 1023:
                        break
                else:
                    rule["affine_at_horizon"] = dict(initial=a**horizon,
                                                      inputs=[b*a**k for k in reversed(range(horizon))])
            rules.append(rule)
    return rules


def _extend(model, layer, alphabet):
    # The first word retained per state is lexicographically least by induction.
    fresh = {}
    for (a, b), (count, word) in layer.items():
        for x in alphabet:
            key = model.step(a, x, False), model.step(b, x, False)
            if key in fresh:
                fresh[key][0] += count
            else:
                fresh[key] = [count, word + (x,)]
    return fresh


def search(model, pair, alphabet, depth=DEPTH, budget=BUDGET):
    """Shortest winner split. Every symbol is independently legal on each step.

    The caller supplies a trusted native.Model and two arbitrary raw states.
    The work limit counts distinct ordered-pair/symbol edges per depth.
    """
    limits(depth, budget)
    require(len(pair) == 2 and all(len(h) == model.n for h in pair), "expected two complete states")
    pair = tuple(tuple(integer(v, -1023, 1023) for v in h) for h in pair)
    require(1 <= len(alphabet) <= 1024, "invalid alphabet size")
    alphabet = sorted(integer(x, 0, 1023) for x in alphabet)
    require(len(set(alphabet)) == len(alphabet), "duplicate reading")
    result = dict(depth=depth, budget=budget, alphabet=alphabet, transitions=0, layers=[],
                  initial=[_decision(model, h) for h in pair], base=list(model.base),
                  sense=list(model.sense), links=list(map(list, model.links)),
                  motor=list(map(list, model.motor)))
    if pair[0] == pair[1]:
        return dict(result, status="EXCLUDED_IDENTICAL")
    fixed = _fixed(model)
    if fixed is not None:
        return dict(result, status="EXCLUDED_FIXED_WINNER", certificate=fixed)

    layer = {pair: [1, ()]}
    patterns = {}
    for t in range(depth + 1):
        if t:
            cost = len(layer) * len(alphabet)
            if cost + result["transitions"] > budget:
                return dict(result, status="UNKNOWN", next_layer_cost=cost)
            layer = _extend(model, layer, alphabet)
            result["transitions"] += cost
        total = split = 0
        best = None
        for states, (count, word) in layer.items():
            total += count
            actions = []
            for h in states:
                winner = native.winner(model.score(h))
                patterns[t % 2, tuple(map(native.sign, h))] = winner
                actions.append(winner)
            if actions[0] != actions[1]:
                split += count
                # Among shortest witnesses prefer greater distance from zero
                # in the nearest coordinate, then the least word.
                key = -min(abs(v) for h in states for v in h), word
                if best is None or key < best:
                    best = key
        require(total == len(alphabet)**t, "lost or duplicated paths")
        result["layers"].append(dict(depth=t, pairs=len(layer), words=total, separated=split))
        if best is not None:
            return dict(result, status="DISTINGUISHED", witness=_witness(model, pair, best[1]),
                        rules=_rules(model, pair, alphabet, patterns, t))
    return dict(result, status="EXCLUDED_THROUGH_BOUND")
