"""Fixed-observation controls for factual state and task history at a cue switch."""
from ...living import native

e, check = native.e, native.check
MODES = ('actual', 'reset', 'flat', 'reverse', 'repeat', 'cold', 'cold_flat',
         'tail1', 'tail2', 'tail4', 'tail8')


def policy(cap):
    strands, width, _, _, _, gain = e.late.p.decode(cap)
    weights = [sum(side[i] for side in strands if i < len(side))
               for i in range(e.late.p.OFFSETS[width])]
    return weights, gain


def states(genes, entry, history):
    """Build fresh states at the switch using only earlier post-action balances."""
    check(len(history) >= 8 and min(history) > 0, 'missing or terminal balance')
    zero = [0]*len(entry)
    constant = [48]*len(history)

    def advance(h, observations):
        for value in observations:
            h = e.next_hidden(genes, h, value)
        return h

    result = dict(actual=advance(entry, history), reset=zero,
                  flat=advance(entry, constant),
                  reverse=advance(entry, history[-2::-1]+history[-1:]),
                  repeat=advance(entry, history[-1:]*len(history)),
                  cold=advance(zero, history), cold_flat=advance(zero, constant))
    for n in (1, 2, 4, 8):
        result['tail'+str(n)] = advance(zero, history[-n:])
    check(tuple(result) == MODES, 'missing history control')
    return result


def readout(base, h, genes, gain):
    # Reconstruct the changed score from scratch, with the original physical term.
    return [v + gain * sum(e.sign(x) * genes[i*(i+9)+2+k] for i, x in enumerate(h))
            for k, v in enumerate(base)]


def ordinary(policy, step):
    f = step['features'].copy()
    f[1] = e.clip(step['before']//8-16)
    return [sum(x*w for x, w in zip(f, policy[16*k:16*k+16], strict=True)) for k in range(7)]


def choices(cap, person, intact, reset, boundaries):
    """Yield the two windows, plus the first live split even if outside a window."""
    genes, gain = policy(cap)
    first = next((i for i, (x, y) in enumerate(zip(intact, reset))
                  if x['action'] != y['action']), None)
    a, b = boundaries
    check(first is None or first >= a, 'split before a reset')
    for window, start, stop in ((1, a, b), (2, b, b+16)):
        if start >= len(intact):
            break
        history = [s['after'] for s in intact[:start]]
        variants = states(genes, person['hidden'], history)
        for i in range(start, min(stop, len(intact))):
            actual = intact[i]
            check(variants['actual'] == actual['hidden'], 'actual history mismatch')
            base = ordinary(person['policy'], actual)
            scores = {k: readout(base, h, genes, gain) for k, h in variants.items()}
            check(scores['actual'] == actual['scores'], 'factual score drift')
            if first is None or i <= first:
                check(i < len(reset), 'unequal exposure before split')
                other = reset[i]
                check(all(actual[k] == other[k] for k in
                          ('uid', 'age', 'tick', 'before', 'fee', 'health', 'site',
                           'cue', 'good', 'stock', 'features')), 'unequal common inputs')
                check(scores['reset'] == other['scores'] and variants['reset'] == other['hidden'],
                      'reset history mismatch')
            if i-start < 16 or i == first:
                answers = {k: (s.index(max(s)), s.count(max(s)) == 1) for k, s in scores.items()}
                yield i, i == first, window if i-start < 16 else None, 5*actual['good'], answers
            if actual['alive']:
                variants = {k: e.next_hidden(genes, h, actual['after'])
                            for k, h in variants.items()}
