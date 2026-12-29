"""Blind, physical endpoint tests. Controllers only see a cue and their own rise."""
from itertools import product
from random import Random
from .ledger import archive, check

SIGNS = (-1, 1)
ORDERS = (SIGNS, SIGNS[::-1])
TREATMENTS = ('full', 'recent', 'masked', 'silent', 'unrelated', 'sham')
CASES = list(product(SIGNS, (0, 1), range(6, 10), ORDERS, ORDERS))


def schedules(seed=7312901, first_error=1, familiar=False):
    rng = Random(seed)
    fake = Random(seed+100000)
    def sign():
        return rng.randrange(2)*2-1
    for _ in range(64):
        good, mode = sign(), rng.randrange(2)
        tape = []
        def offer(first=False, flip=False):
            cue = sign()
            tape.append((cue, int((cue == good) ^ flip), fake.randrange(2), first))
        for _ in range(8):
            offer()
        for _ in range(32):
            gap = 1+rng.randrange(5) if familiar else 6+rng.randrange(4)
            tape.extend([(0, 0, 0, False)]*gap)
            mode ^= rng.randrange(16) == 0
            error = rng.randrange(8) < first_error
            if mode:
                good = -good
            for i in range(12):
                offer(i == 0, error and i == 0)
        yield tape


def twin(case, reversal, number, irregular=None):
    good, mode, gap, probes, marks = case
    fake = Random(5019081+number)
    tape = []
    rng = irregular
    def block(order, bad=False):
        for cue in order:
            tape.append((cue, int(cue == good and not bad), fake.randrange(2), False))
    def pause(critical=False):
        nonlocal good
        length = gap if critical or rng is None else 6+rng.randrange(4)
        tape.extend([(0, 0, 0, False)]*length)
        if mode:
            good = -good
    for j in range(4):
        if j:
            pause()
        order = list(SIGNS*4)
        if rng is not None:
            rng.shuffle(order)
        block(order)
    pause(True)
    cue = good
    if reversal:
        mode ^= 1
        good = -good
    loss = len(tape)
    block((cue,), True)
    block(probes)
    score = []
    for i in range(3):
        if i:
            pause()
        score.extend((len(tape), len(tape)+1))
        block(ORDERS[rng.randrange(2)] if i and rng is not None else marks)
    return tape, loss, score


def twins(irregular=False):
    rng = Random(7312903) if irregular else None
    for n, case in enumerate(CASES):
        if irregular:
            start = rng.getstate()
        a, t, idx = twin(case, False, n, rng)
        if irregular:
            rng.setstate(start)
        b, t2, idx2 = twin(case, True, n, rng)
        check(t == t2 and idx == idx2 and a[:t+1] == b[:t+1], 'shared loss')
        check([x[0] for x in a] == [x[0] for x in b], 'cue leak')
        check([a[j][1] ^ b[j][1] for j in idx] == [1,1,0,0,1,1], 'rule')
        yield a, b, t, idx


def strategy(kind):
    """Bit zero codes preference, bit one the rule, bit two a gap.
    The two-loss comparator also uses bit three to mark suspicion.
    """
    check(kind in ('immediate', 'wait', 'ignore', 'skip', 'fixed'), 'strategy')
    def transition(s, cue):
        pref, mode, gap, pending = s&1, (s>>1)&1, (s>>2)&1, s&8
        if not cue:
            dst = (pref ^ (mode and not gap)) | (mode<<1) | 4 | pending
            return 0, dst, dst
        take = int(cue == 2*pref-1)
        if not take or (gap and kind in ('ignore', 'skip')):
            dst = s & ~4
            return (0 if gap and kind == 'skip' else take), dst, dst
        dst = s & 3
        if kind == 'wait' and not pending:
            return take, dst | 8, dst
        return take, dst ^ (1 if kind == 'fixed' else 3), dst
    return tuple(tuple(transition(s,c) for c in (-1,0,1))
                 for s in range(16 if kind == 'wait' else 8))


def live(m, tape, treatment='full', trace=None, inject=None):
    state = 0
    energy = 64
    returns = right = 0
    recent = []
    for j,(cue, good, decoy, first) in enumerate(tape):
        if treatment in ('recent','masked'):
            state = 0
            for k, rise in recent:
                take, lo, hi = m[state][k]
                state = hi if rise and (take or treatment == 'recent') else lo
        if inject and j == inject[0]:
            state = inject[1]
        k = cue+1
        gather, lo, hi = m[state][k]
        energy += (6 if good else -10) if gather else -1
        if first:
            returns += 1
            right += gather == good
        if trace is not None:
            trace.append((state, gather, int(gather == good), energy))
        if energy <= 0:
            break
        rise = gather and good
        if treatment == 'unrelated':
            rise = gather and decoy
        elif treatment == 'silent':
            rise = 0
        elif treatment in ('recent','masked'):
            recent = recent[-1:] + [(k,rise)]
        state = hi if rise else lo
        if treatment == 'sham':
            saved = state
            state = 0
            state = saved
    return energy-64, int(energy > 0), returns, right


def outcome(m, tapes, treatment):
    by_life = (live(m, tape, treatment) for tape in tapes)
    return dict(zip(('net','survive','observed','right'),map(sum,zip(*by_life)),strict=True))


def pair(m, data, treatment='full', reset=False):
    a,b,t,idx = data
    x,y = [],[]
    live(m, a, treatment, x)
    live(m, b, treatment, y)
    check(x[:t+1] == y[:t+1], 'unequal histories')
    seen = len(x) > t
    eat = seen and x[t][1]
    sampled = eat and all(len(r) > t+2 and (r[t+1][1] or r[t+2][1]) for r in (x,y))
    if reset and sampled and len(x)>idx[0]:
        y = []
        live(m, b, treatment, y, (idx[0],x[idx[0]][0]))
    def ok(trace, positions):
        return all(len(trace) > j and trace[j][2] for j in positions)
    left, right = ok(x,idx), ok(y,idx)
    both = sampled and left and right
    return dict(reach=int(seen), eat=int(eat), sample=int(sampled),
                deaths=sum(len(r)<len(a) or r[-1][3]<=0 for r in (x,y)),
                error_exception=int(eat and len(x)>t+1 and not x[t+1][2]),
                error_change=int(eat and len(y)>t+1 and not y[t+1][2]),
                exception=int(sampled and left), change=int(sampled and right),
                early=int(sampled and ok(x,idx[:2]) and ok(y,idx[:2])),
                late=int(sampled and ok(x,idx[-2:]) and ok(y,idx[-2:])),
                both=int(both))


def paired(m, cases, treatment='full'):
    values = [pair(m,d,treatment) for d in cases]
    return {k:sum(r[k] for r in values) for k in values[0]}


TAPES, TWINS = list(schedules()), list(twins())


def evaluate(m, treatment, tapes=TAPES):
    return {**outcome(m,tapes,treatment), **paired(m,TWINS,treatment)}


def examine(code, repeat=False):
    if code == '-':
        return {}
    m = archive.machine(code,1)
    tapes = list(schedules(7312902)) if repeat else TAPES
    results = {k:evaluate(m,k,tapes) for k in TREATMENTS}
    check(results['full'] == results['sham'], 'sham mismatch')
    check(all(not results[k]['both'] for k in ('silent','unrelated')), 'feedback leak')
    return results
