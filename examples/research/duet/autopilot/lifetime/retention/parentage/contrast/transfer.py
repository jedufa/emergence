"""Reciprocal state transfer at every common decision, before observing any later result."""
from functools import lru_cache

from . import history as h
from .native import check

def mix(a, b, mask):
    return tuple(y if mask & (1 << i) else x for i, (x, y) in enumerate(zip(a, b, strict=True)))


def indices(mask):
    return ''.join(str(i+1) for i in range(mask.bit_length()) if mask & (1 << i))


def minimal(masks):
    return '/'.join(indices(m) for m in masks if not any(n != m and n & m == n for n in masks))


def both(ordinary, stale, forward, reverse):
    a, b = h.d.best(ordinary), h.d.best(stale)
    u, v = h.d.best(forward), h.d.best(reverse)
    return (u[0], v[0]) == (b[0], a[0]) and a[0] != b[0] and min(a[1],b[1],u[1],v[1]) > 0


def motors(ordinary, stale):
    success = []
    for i in range(7):
        a = mix(ordinary, stale, 1 << i)
        b = mix(stale, ordinary, 1 << i)
        if both(ordinary, stale, a, b):
            success.append(i)
    return success


def analyze(circuit, trace, start, trial, counts):
    """Stop a hybrid on the first different action before the preselected target."""
    choice = len(trace)
    factual = trace[-1].scores
    stale = trial.scores[-1]
    check(trial.result == 'P' and trial.choice == choice, 'not a terminal event')
    check(both(factual, stale, stale, factual), 'not strict')

    @lru_cache(None)
    def finish(i, state):
        values = circuit.read(state, trace[i].base)
        if i+1 == choice:
            return values
        if h.d.best(values)[0] != trace[i].pay.act:
            return None
        return finish(i+1, circuit.advance(state, trace[i].pay.balance))

    size = 1 << circuit.width
    timeline = []
    for delay, peer in enumerate(trial.states):
        i = start+delay
        own = trace[i].state
        winners, scores, early = [], [], 0
        for mask in range(size):
            first = finish(i, mix(own, peer, mask))
            second = finish(i, mix(peer, own, mask))
            if first is None or second is None:
                early += 1
                continue
            if both(factual, stale, first, second):
                winners.append(mask)
            if (first, second) == (stale, factual):
                scores.append(mask)
        check(size-1 in scores and 0 not in winners and set(scores) <= set(winners),
              'identity or whole-state transfer')
        counts['evaluated'] += size
        counts['winners'] += len(winners)
        counts['scores'] += len(scores)
        counts['earlier'] += early
        timeline.append(minimal(scores))
    finish.cache_clear()
    changes = [delay for delay, values in enumerate(trial.scores)
               if trace[start+delay].scores != values]
    counts['gather_only'] += int(motors(factual, stale) == [5])
    handoff = set(timeline[3:-1]) == {'4'} and timeline[-1] == '6'
    same = set(timeline[3:]) == {'5'}
    payment = bool(trace[start-1].pay.parent)
    check((handoff, same) == (payment, not payment), 'transfer role changed')
    counts['handoffs'] += int(handoff)
    counts['same_row'] += int(same)
    counts['prior_score_changes'] += len(changes)-1
    counts['longest_unchanged_scores'] = max(counts['longest_unchanged_scores'],
                                             changes[-1]-changes[-2]-1 if len(changes)>1 else changes[-1])
    # Infer the alternating response from an independent unit input. This
    # scalar check uses neither the original reading nor its substitute.
    check(len(timeline[-1]) == 1, 'nonunique readout')
    row = int(timeline[-1])-1
    unit = [circuit.response(delay, 1)[row] for delay in range(4, len(timeline))]
    check(abs(unit[0]) == (2 if payment else 3), 'different response amplitude')
    if all(x == -y for x,y in zip(unit, unit[1:])):
        counts['alternates'] += 1
        counts['doubled'] += int(abs(unit[0]) == 2)
        counts['tripled'] += int(abs(unit[0]) == 3)
