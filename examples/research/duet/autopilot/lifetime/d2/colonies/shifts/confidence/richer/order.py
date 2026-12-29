"""Find the shortest pair of voluntary histories in the richer signed ecology.

Usage: hit = search(56_digit_genome, start=0, max_ticks=10)
A hit is a JSON-safe dict. 'cues', 'actions', 'strong', 'weak' describe
the *entire training prefix*, including the last shared gain. 'G' = +9,
'L' = -10, '.' = rest (-1). Both forks then gather S voluntarily.
The two histories have identical cues, actions and final energy. They can
differ only on earlier payments. Blanks cost as usual and give no evidence.
The signed readout inspects both options on separate, unadvanced copies.
The posterior probabilities are for the NEXT OFFER paying if S is gathered,
not for a hidden variable. They use the actual exposed transition and
inversion rates; neither posterior nor hidden state enters the controller.

start, energy and prior are for the beginning of the common search. If
starting mid-life, supply the posterior probability of a positive hidden
sign after the preceding offer, BEFORE the next switch, and current energy.
An arbitrary state with a neutral prior is a conditional capability test,
not evidence of natural occurrence. No leading blank is allowed. Each
internal run of blanks has length 1..5. max_ticks includes the shared final
gain but excludes the fixed diagnostic loss(es). A miss concerns only this
bounded search. Run this file directly for synthetic tests.
"""
from collections import defaultdict, deque
from fractions import Fraction
from functools import lru_cache
from itertools import product


@lru_cache(maxsize=16384)
def _inverse(t, observation):
    """Pull an open probability bound back through one signed observation.

    With p = P(S true), switch first to q = (1+30p)/32. A gather
    reweights q by 7:1 or 1:7. A refusal merely advances the hazard.
    The update is strictly increasing, so inequality directions are kept.
    -1 and 2 mean beyond the feasible interval; strict endpoints matter.
    """
    if t < 0 or t > 1:
        return t
    a = 7 if observation == 1 else 1
    b = 7 if observation == -1 else 1
    yes = a * (t.denominator - t.numerator)
    no = b * t.numerator
    num, den = 31*no - yes, 30*(yes + no)
    return -1 if num < 0 else 2 if num > den else Fraction(num, den)


def _payment(p):
    # Next signed opportunity: switch with probability 1/32, invert with 1/8.
    return (19 + 90*p) / 128


def _update(p, obs):
    q = (1 + 30*p) / 32
    if obs == 1:
        return 7*q / (1 + 6*q)
    if obs == -1:
        return q / (7 - 6*q)
    return q


# Work backwards from the test, through a shared loss then a shared gain.
# For strong histories the bound after the loss implies both earlier
# preference bounds. Even p=1 before GLL gives P(next S) < .47.
# The weak history needs the .53 lower bound just after the shared gain.
HI, LO = (Fraction(128*n-1900, 9000) for n in (53, 47))
INITIAL = (_inverse(_inverse(HI, -1), 1), _inverse(HI, 1),
           _inverse(_inverse(LO, -1), 1))


def _machine(genome):
    if (len(genome) != 56 or set(genome)-set('01234567') or
            set(genome[:8]) & set('25')):
        raise ValueError('expected a legal 56-digit genotype')
    x = tuple(map(int, genome))
    return [{cue: ((x[z] >> (cue+1)) & 1, x[10+6*z+2*cue], x[11+6*z+2*cue])
             for cue in (-1, 0, 1)} for z in range(8)]


def _pref(m, z, s):
    return m[z][s][0] and not m[z][-s][0]


def _targets(m, s):
    """Pairs just BEFORE a shared gain S, classified by later behavior."""
    strong, weak = [], []
    for z in range(8):
        take, _, after = m[z][s]
        _, fail, win = m[after][s]
        if take and _pref(m, after, s) and _pref(m, win, s):
            if _pref(m, fail, -s):
                weak.append(z)
            if _pref(m, fail, s) and _pref(m, m[fail][s][1], -s):
                strong.append(z)
    return tuple(product(strong, weak))


def _edges(m, start, limit, blanks):
    """Forward distance bound ignoring survival, probability and blank run."""
    reverse = defaultdict(list)
    distance = {(start, start, 0): 0}
    work = deque(distance)
    seen = set()
    forward = defaultdict(list)
    while work:
        u, v, diff = work.popleft()
        if (u, v) not in seen:
            seen.add((u, v))
            for cue in ((-1, 1, 0) if blanks else (-1, 1)):
                take, lo, hi = m[u][cue]
                other, lose, win = m[v][cue]
                if take != other:
                    continue
                choices = (0, 1) if take and cue else (0,)
                for a, b in product(choices, repeat=2):
                    x, y = (hi if a else lo), (win if b else lose)
                    ga = 19*a - 10 if take else -1
                    gb = 19*b - 10 if take else -1
                    reverse[x, y].append((u, v, cue, ga, gb, a - b))
                    forward[u, v].append((x, y, a - b))
        depth = distance[u, v, diff]+1
        for x, y, change in forward[u, v]:
            k = (x, y, diff+change)
            if depth + abs(k[2]) <= limit and k not in distance:
                distance[k] = depth
                work.append(k)
    return reverse, distance


def _dominates(a, b):
    # Same controller pair, required gain-count difference, initial blank
    # run and suffix length. Every feasible prefix of b works for a.
    return (a[3] <= b[3] and a[4] <= b[4] and a[0] <= b[0] and
            a[1] <= b[1] and a[2] >= b[2])


def _insert(layer, key, candidate):
    bucket = layer[key]
    if any(_dominates(old, candidate) for old in bucket):
        return
    bucket[:] = [old for old in bucket if not _dominates(candidate, old)]
    bucket.append(candidate)


def _search_sign(m, start, s, targets, limit, energy, p, reverse, distance):
    # Node = (min strong belief, min/max weak belief, required energies,
    #         chronological suffix). At the test both energies must exceed
    # 20 to survive the double loss on the strong copy, so before +9 we
    # need at least 12 in each copy. diff counts gains already obtained by
    # strong minus weak PRIOR to the suffix (actions are always identical).
    layer = defaultdict(list)
    for u, v in targets:
        if (u, v, 0) in distance:
            layer[u, v, 0, 0].append((*INITIAL, 12, 12, ((s, 9, 9),)))
    for n in range(1, limit+1):
        for a, b, c, e, f, events in layer.get((start, start, 0, 0), ()):
            if a < p and b < p < c and max(e, f) <= energy:
                return events
        if n == limit or not layer:
            break
        new = defaultdict(list)
        for (x, y, diff, run), nodes in layer.items():
            for u, v, cue, ga, gb, change in reverse[x, y]:
                d = diff - change
                if distance.get((u, v, d), limit+1) > limit-n-1:
                    continue
                gap = 0 if cue else run+1
                if gap > 5:
                    continue
                for a, b, c, e, f, events in nodes:
                    if cue:
                        sa = s*cue*(1 if ga == 9 else -1) if ga != -1 else 0
                        sb = s*cue*(1 if gb == 9 else -1) if gb != -1 else 0
                        a = _inverse(a, sa)
                        b, c = _inverse(b, sb), _inverse(c, sb)
                        if a >= 1 or b >= c or c <= 0 or b >= 1:
                            continue
                    e, f = max(1, e-ga), max(1, f-gb)
                    if max(e, f) > energy+9*(limit-n-1):
                        continue
                    _insert(new, (u, v, d, gap), (a, b, c, e, f, ((cue, ga, gb),)+events))
        layer = new
    return None


def _replay(m, z, s, balance, prior, events, arm):
    """Forward-check exact probabilities, voluntary actions and survival."""
    p = prior if s == 1 else 1 - prior
    for event in events:
        cue, net = event[0], event[arm]
        take, lo, hi = m[z][cue]
        assert take == (net != -1) and (net != 9 or cue)
        z = hi if net == 9 else lo
        balance += net
        assert balance > 0
        if cue:
            obs = s*cue*(1 if net == 9 else -1) if take else 0
            p = _update(p, obs)
    take, loss, gain = m[z][s]
    again = m[loss][s][1]
    assert take and _pref(m, z, s) and _pref(m, gain, s)
    assert _pref(m, loss, s if arm == 1 else -s)
    pl = _update(p, -1)
    probs = dict(pre=_payment(p), reward=_payment(_update(p, 1)), loss=_payment(pl))
    assert min(probs['pre'], probs['reward']) > Fraction(53, 100)
    if arm == 1:
        assert _pref(m, again, -s) and balance > 20
        probs['second_loss'] = _payment(_update(pl, -1))
        assert probs['loss'] > Fraction(53, 100) and probs['second_loss'] < Fraction(47, 100)
    else:
        assert balance > 10 and probs['loss'] < Fraction(47, 100)
    return z, balance, {k:float(v) for k, v in probs.items()}


def search(genome, start=0, max_ticks=10, *, energy=64, prior=Fraction(1, 2),
           sign=None, blanks=True):
    """Return a shortest witness over the specified signs or None. See module."""
    m = _machine(genome)
    prior = Fraction(str(prior))
    if (start not in range(8) or max_ticks < 1 or energy < 1 or
            not 0 <= prior <= 1 or sign not in (None, -1, 1)):
        raise ValueError('invalid initial conditions')
    signs = (-1, 1) if sign is None else (sign,)
    candidates = [(s, ts) for s in signs if (ts := _targets(m, s))]
    if not candidates or max_ticks < 3:
        return None
    reverse, distance = _edges(m, start, max_ticks-1, blanks)
    result = None
    for s, ts in candidates:
        events = _search_sign(m, start, s, ts, max_ticks, energy,
                              prior if s == 1 else 1-prior, reverse, distance)
        if events:
            x, e, pa = _replay(m, start, s, energy, prior, events, 1)
            y, f, pb = _replay(m, start, s, energy, prior, events, 2)
            assert e == f and x != y and events[-1] == (s, 9, 9)
            max_ticks = len(events)-1
            tag = {9:'G', -10:'L', -1:'.'}
            result = dict(start=start, sign=s, ticks=len(events),
                          cues=[c for c, _, _ in events],
                          actions=[int(a != -1) for _, a, _ in events],
                          strong=''.join(tag[a] for _, a, _ in events),
                          weak=''.join(tag[b] for _, _, b in events),
                          states=[x, y], energy=e, p_strong=pa, p_weak=pb)
    return result


if __name__ == '__main__':
    # Two four-state ladders. This toy has an explicit feasible pair
    # GGLGGLG vs GGGGLLG, although a shorter witness can exist.
    toy = '11114444'
    for z in range(8):
        base, idx = z - z%4, z%4
        for cue in (-1, 0, 1):
            if cue != (-1 if base == 0 else 1):
                toy += str(z)*2
            else:
                toy += str([4-base,base,base+3,base+3][idx])
                toy += str(base+[1,2,2,0][idx])
    for start in (0, 4):
        hit = search(toy, start, 7)
        assert hit and not search(toy, start, hit['ticks']-1)
        assert search(toy, start, 7, blanks=False)
        assert not search(toy, start, 3, energy=1)
    assert not search('0'*56)
    print(hit)
