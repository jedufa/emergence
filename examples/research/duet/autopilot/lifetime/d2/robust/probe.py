"""Two legal links in a synthetic circuit, no change to the reader."""
from dataclasses import replace
from itertools import product

from ..represent.circuit import ORDER
from ...association import protocol
from ...reversal.census import check

AXES = tuple(product((1, -1), repeat=3))
GRID = tuple(product(range(1,48), repeat=2))
MODES = ('original', 'E', 'F', 'both')
ZERO = (0,) * 6
GAPS = (6, 7)


def factors(mode):
    check(mode in MODES, 'unknown edit')
    return 1+int(mode in ('E', 'both')), 1+int(mode in ('F', 'both'))


def design(mode):
    rows = list(ORDER.rows)
    for i, factor in enumerate(factors(mode), 4):
        check(rows[i][1] == 0, 'occupied link')
        rows[i] = (rows[i][0], factor-1, *rows[i][2:])
    return replace(ORDER, rows=tuple(rows))


def registered(a, d):
    return 24 <= a < d <= 47 and 3*a+d < 120


def domain(a, d):
    return 24 <= a < d <= 47 and 3*a+d <= 120


def final(mode, a, d, g, s, h, q):
    """Closed form on the prescribed grid from a zero start."""
    check(1 <= a <= 47 and 1 <= d <= 47 and g in GAPS and (s,h,q) in AXES, 'outside grid')
    e, f = factors(mode)
    z = 4*a*s-2*d*h
    w = 336-z
    if g == 6:
        A, B, active, old, delayed = 48+2*a*q, 336-a*q, w, -a*q, z
    else:
        A, B, active, old, delayed = 2*a*q, 384-a*q, z, 48-a*q, w
    state = A, B, A+active, A-active, e*old+delayed, f*old-delayed
    check(max(map(abs, state)) < 1023, 'clipped endpoint')
    return state


def ordered(a, d, g, s, h, q):
    return (48-a*s,48+a*s,48+d*h,48,48+a*s,48-a*s,48-d*h,
            *((48,)*g),48-a*q,48+a*q)


def outcomes(mode):
    net = design(mode)
    grid = {}
    for a,d in GRID:
        grid[a,d] = tuple(sum(s*h*q*net.signed(final(mode,a,d,g,s,h,q)) > 0
                              for s,h,q in AXES) for g in GAPS)
    return grid


def runs(pairs):
    """Inclusive endpoints. Check each range before compressing it."""
    out = []
    for a in range(1,48):
        values = sorted(d for x,d in pairs if x == a)
        if values:
            check(values == list(range(values[0], values[-1]+1)), 'internal hole')
            out.append([a, values[0], values[-1]])
    return out


def measure():
    original, report = set(), {}
    target = {pair for pair in GRID if registered(*pair)}
    for mode in MODES:
        grid = outcomes(mode)
        passed = {pair for pair in GRID if grid[pair] == (8,8)}
        if mode == 'original':
            original = passed
        if mode == 'both':
            check(passed == {pair for pair in GRID if domain(*pair)} and target <= passed,
                  'sign criterion')
        report[mode] = dict(by_gap=[sum(x == 8 for x in group) for group in zip(*grid.values(), strict=True)],
                            passed=len(passed), by_cue=runs(passed), gains=len(passed-original),
                            losses=len(original-passed), predicted=len(target & passed))
    return report


def probes(g):
    yield 'normal', None
    yield 'sham', None
    yield 'reset', None
    yield 'ablated', None
    yield 'level', None
    for value in (36,60):
        for j in range(g):
            yield str(value), j


def control(net, d, g, s, h, q, condition, j):
    a = 24
    tape = list(ordered(a,d,g,s,h,q))
    check(tuple(5 if x*y*z > 0 else 0 for x,y,z in AXES) == protocol.TARGETS, 'axis order')
    if condition == 'level':
        for i in (0,4,len(tape)-2):
            tape[i+1] = tape[i]
    if j is not None:
        check(0 <= j < g and tape[7+j] == 48 and condition in ('36','60'), 'distraction')
        tape[7+j] = int(condition)
    diagonal = condition != 'ablated'
    initial = state = ZERO
    start = 0
    for i, x in enumerate(tape):
        if i == len(tape)-2 and condition in ('sham','reset'):
            initial = state = ZERO if condition == 'reset' else tuple(list(state))
            start = i
        state = net.step(state, x, diagonal)
    if condition in ('normal','sham'):
        check(state == final('both',a,d,g,s,h,q), 'control disagreement')
    return initial, tuple(tape[start:]), diagonal, state


def controls():
    net = design('both')
    out = {}
    for d,g in product((36,35), GAPS):
        row = out[f'{d}_{g}'] = {}
        for case,j in probes(g):
            score = sum(s*h*q*net.signed(control(net,d,g,s,h,q,case,j)[-1]) > 0 for s,h,q in AXES)
            if j is None:
                row[case] = score
            else:
                row.setdefault(case, []).append(score)
    return out
