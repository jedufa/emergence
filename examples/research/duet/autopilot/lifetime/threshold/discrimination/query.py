"""Matched physical tests and isolated terminal interventions."""
from .model import (GATHER, LENGTHS, Path, REST, SCENTS, SIDES,
                    analytic_h, analytic_scores, check, scan, step, t, train)

BASE = ('fixed', 'same', 'cross')
METHODS = ('intact', 'sham', 'silent', 'rest', 'gather')


def stocks(tape, policy, n, energy):
    """Use only the physiology and present inputs with no private contributions."""
    def gap(stock):
        f = scan.features(tape, n, energy, stock, 0)
        scores = t.o.s.source.dot(policy, f, [0]*7)
        return abs(scores[REST]-scores[GATHER]), stock, scores

    cap = tape[n]['stock']
    distance, cross, scores = min(gap(s) for s in range(7, cap+1))
    return dict(fixed=min(38, cap), same=min(75, cap), cross=cross,
                gap=distance, scores=scores, energy=energy, supply=cap)


def terminal(tape, policy, genes, log, path, key, stock, cue, full=True):
    tick = len(path.balances)
    state = path.energy, path.hidden
    methods = METHODS if full else ('intact', 'rest', 'gather')
    q = {}
    for good in (0, 1):
        for mode in methods:
            d = step(tape, policy, genes, log, tick, state, stock, cue, good, mode)
            q[mode, good] = d
            check(d.features == q['intact', good].features, 'intervention changed inputs')
            if good:
                other = q[mode, 0]
                check((d.action, d.scores, d.features) == (other.action, other.scores, other.features),
                      'query quality leaked')
        for mode in methods:
            d = q[mode, good]
            calibration = q['gather' if d.action == GATHER else 'rest', good]
            check((d.action, d.after, d.alive, d.hidden) ==
                  (calibration.action, calibration.after, calibration.alive, calibration.hidden),
                  'payoff mismatch')
        if full:
            check(q['intact', good] == q['sham', good], 'sham changed decision')
    path.queries[key, cue] = q


def verify_identity(order, paths):
    """The three versions of each order should be identical after earning the same meals."""
    neutral = paths['N']
    for side in ('A', 'B'):
        other = paths[side]
        if neutral.status != 'C' or other.status != 'C':
            continue
        check((neutral.balances, neutral.hidden) == (other.balances, other.hidden),
              'unmatched history')
        for key, modes in other.queries.items():
            for test, d in modes.items():
                check(d == neutral.queries[key][test], 'matched cue or payoff drift')
    if neutral.status == 'C':
        for q in neutral.queries.values():
            check(q['intact', 0].scores == analytic_scores(order, q['silent', 0].scores),
                  'timing rule failed')


def design(tape, policy):
    choices = {n: stocks(tape, policy, n, 16-n) for n in LENGTHS}
    for n in (10, 12):
        choices[n+1] = stocks(tape, policy, n+1, 16-n+6)
    return choices


def extra(tape, policy, genes, log, order, path, stock):
    n = len(order)
    d = step(tape, policy, genes, log, n, (path.energy, path.hidden), tape[n]['stock'], 40, 1)
    status = 'D' if not d.alive else 'C' if d.action == GATHER else 'R'
    new = Path(status, d.after, d.hidden, path.balances + (d.after,), {})
    path.extra = new
    if status != 'C':
        return
    check(new.energy == 22-n and new.hidden == (0, -new.energy-analytic_h(order)),
          'extra meal mismatch')
    terminal(tape, policy, genes, log, new, 'cross', stock, 0)
    q = new.queries['cross', 0]
    check(q['intact', 0].scores == analytic_scores(order, q['silent', 0].scores, True),
          'extended timing prediction')


def replay(tape, policy, genes, log, order, design, ranges):
    n = len(order)
    choices = design[n]
    paths = {}
    for side in SIDES if n == 12 else SIDES[:3]:
        path = train(tape, policy, genes, log, order, side)
        paths[side] = path
        if path.status != 'C':
            continue
        if side == 'H':
            terminal(tape, policy, genes, log, path, 'cross', choices['cross'], 0)
            q = path.queries['cross', 0]
            check(q['intact', 0].scores == analytic_scores(order, q['silent', 0].scores),
                  'abundance timing prediction')
            base = paths['N']
            if base.status == 'C':
                check((path.balances, path.hidden, q) ==
                      (base.balances, base.hidden, base.queries['cross', 0]),
                      'acquisition stock changed matched physical test')
        else:
            for key in BASE:
                for cue in SCENTS if side == 'N' else (39, 41):
                    terminal(tape, policy, genes, log, path, key, choices[key], cue, side == 'N')
            h = path.hidden[1]
            if side == 'N' and h not in ranges:
                readings = []
                for stock in range(7, choices['supply']+1):
                    d = step(tape, policy, genes, log, n, (path.energy, path.hidden), stock, 0, 1)
                    readings.append(d.action)
                ranges[h] = (order, readings)
        if side in ('N', 'H') and n >= 10:
            extra(tape, policy, genes, log, order, path, design[n+1]['cross'])
    verify_identity(order, paths)
    return paths
