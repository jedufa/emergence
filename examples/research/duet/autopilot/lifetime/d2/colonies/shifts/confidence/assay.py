"""Common-world replay, voluntary order forks and a strength ladder."""
from itertools import product
from random import Random
from .ledger import archive, check

# Cue columns throughout this module are 0 (negative), 1 (empty), 2 (positive).
SIGNS = (0, 2)
CASES = tuple(product(SIGNS, (False, True), (0, 2, 5)))
PRIMARY = ('GGGLGG', 'GGGGLG')
CALIBRATED = ('GLLGGG', 'GGGLLG')


def tapes(seed=48019001, count=64, length=192, gap=5, hazard=16, error=1):
    """Offer entries are (cue column, would pay if gathered)."""
    r = Random(seed).randrange
    for _ in range(count):
        sign = 2*r(2)
        events = []
        for j in range(length):
            if r(512) < hazard:
                sign = 2-sign
            paid = 2-sign if r(8) < error else sign
            cue = 2*r(2)
            events.append((cue, cue == paid))
            if j < length-1 and r(5) == 0:
                events.extend([(1, False)]*(1+r(gap)))
        yield tuple(events)


def play(table, lives, gain=6):
    net = alive = events = good = bad = 0
    for life in lives:
        state, energy = 0, 64
        for k, pays in life:
            take, lo, hi = table[state][k]
            rise = take and pays
            good += rise
            bad += take and not pays
            events += 1
            energy += (gain+10)*rise - 9*take - 1
            if energy <= 0:
                break
            state = hi if rise else lo
        net += energy-64
        alive += energy > 0
    check(net == (gain+1)*good-9*bad-events, 'payment')
    return net, alive, good, bad, events


def select(t, state):
    x, _, y = t[state]
    return 0 if x[0] and not y[0] else 2 if y[0] and not x[0] else None


def fork(t, state, k, energy):
    """Score only selective, surviving copies. Read without advancing time."""
    if select(t, state) != k or energy <= 10:
        return 'unavailable'
    _, loss, gain = t[state][k]
    if select(t, gain) != k:
        return 'reward'
    if select(t, loss) == 2-k:
        return 'switch'
    if select(t, loss) != k:
        return 'other'
    if energy > 20 and select(t, t[loss][k][1]) == 2-k:
        return 'tolerate'
    return 'hold'


def prepare(t, k, prefix, gap, history, gain=6):
    state, energy = 0, 64
    if prefix:
        take, state, _ = t[state][2-k]
        energy -= 1+9*take
    for event in history:
        take, lo, hi = t[state][k]
        if not take:
            return None
        state = hi if event == 'G' else lo
        energy += gain if event == 'G' else -10
        for _ in range(gap):
            take, state, _ = t[state][1]
            energy -= 1+9*take
        if energy <= 0:
            return None
    return state, energy


def twins(t, pattern, k, prefix, gap, gain=6):
    pair = [prepare(t, k, prefix, gap, h, gain) for h in pattern]
    if None in pair:
        return 'unreached'
    (a, ea), (b, eb) = pair
    if ea != eb or select(t, a) != k or select(t, b) != k:
        return 'unmatched'
    if a == b:
        return 'same'
    u, v = fork(t, a, k, ea), fork(t, b, k, eb)
    if (u, v) == ('tolerate', 'switch'):
        return 'pass'
    if (v, u) == ('tolerate', 'switch'):
        return 'reverse'
    return 'other'


def masks(t, pattern=PRIMARY, gain=6):
    results = [twins(t, pattern, *case, gain=gain) for case in CASES]
    return tuple(sum((1 << j) for j, r in enumerate(results) if r in keep)
                 for keep in (('pass',), ('reverse',), ('pass','reverse','other','same'),
                              ('pass','reverse','other'), ('pass','reverse','other','same','unmatched')))


def ladder(t, k, padded, start=0):
    result = []
    for n in range(1, 7):
        state = start
        for _ in range(6-n if padded else 0):
            if t[state][1][0]:
                break
            state = t[state][1][1]
        else:
            for _ in range(n):
                if not t[state][k][0]:
                    break
                state = t[state][k][2]
            else:
                result.append(fork(t, state, k, 64))
                continue
        result.append('unavailable')
    return result


def gradient(t, k, start=0):
    left, right = [ladder(t, k, flag, start) for flag in (True, False)]
    if left[0] != 'switch' or right[0] != 'switch':
        return 0
    return sum(1 << i for i in range(5) if left[i+1] == right[i+1] == 'tolerate')


def witness():
    """Designed reference. At strength 3 or 4 a loss resets to 1 without reversal."""
    actions = [1]*4+[4]*4
    next_states = []
    for u in range(8):
        s, level = divmod(u, 4)
        for k in range(3):
            if k == 2*s:
                next_states.extend([4*(s ^ (level < 2)), 4*s+min(3,level+1)])
            else:
                next_states.extend([u,u])
    return ''.join(map(str, actions+next_states))


def ideal(history):
    """Next signed probability of a paying meal on S, all offers observed."""
    p = .5
    for v in history:
        check(v in 'GL', 'observation')
        q = (1+30*p)/32
        p = 7*q/(1+6*q) if v == 'G' else q/(7-6*q)
    return 1/8+.75*(1+30*p)/32


def score(code, lives, gain=6):
    if code == '-':
        return (0,)*17
    t = archive.machine(code, True)
    return (*masks(t, PRIMARY, gain), *masks(t, CALIBRATED, gain),
            *(gradient(t,k) for k in SIGNS), *play(t, lives, gain))
