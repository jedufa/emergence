"""Lossless winner formulas at detached W32 offer boundaries.

A formula carries only a basis of the recurrent input sums. The signed
substitutions, invariant intervals and action tables are specific to the
four starting states and the supplied cue alphabet. See REDUCTION.md.
"""
from bisect import bisect_right
from collections import deque
from fractions import Fraction
from itertools import combinations, product
import json
from math import lcm
import subprocess


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _clip(x):
    return min(1023, max(-1023, x))


def _sign(x):
    return (x > 0) - (x < 0)


def _dot(row, values):
    return sum(a*v for a, v in zip(row, values, strict=True))


def _image(row, box):
    lo = hi = row[0]
    for w, (a, b) in zip(row[1:], box, strict=True):
        lo += w*(a if w > 0 else b)
        hi += w*(b if w > 0 else a)
    return _clip(lo), _clip(hi)


def _alias(i, w, rows, starts):
    # Check preservation under simultaneous update, using oddness of clip.
    for j in rows:
        for d in (1, -1):
            if any(s[i] != d*s[j] for s in starts):
                continue
            candidate = w.copy()
            candidate[2+j] += d*candidate[2+i]
            candidate[2+i] = 0
            if candidate == [d*x for x in rows[j]]:
                return j, d
    return None


def _enclosure(links, starts):
    """Fold constants and signed copies. Each rule is [bias, sense, *memory]."""
    m = len(links)
    rows, aliases, limits = {}, [], {}
    for i, weights in enumerate(links):
        w = [0, weights[0]] + [0]*m
        for a, (j, d) in zip(weights[1:-1], aliases, strict=True):
            if j is None:
                w[0] += a*d
            else:
                w[2+j] += a*d
        w[2+i] = weights[-1]
        lo, hi = min(s[i] for s in starts), max(s[i] for s in starts)
        while True:
            # Only earlier rows and this diagonal can have nonzero weights.
            box = [(12, 84)] + [limits.get(k, (lo, hi)) for k in range(m)]
            left, right = _image(w, box)
            if lo <= left and right <= hi:
                break
            lo, hi = min(left, lo), max(right, hi)
        if lo == hi:
            aliases.append((None, lo))
        elif (pair := _alias(i, w, rows, starts)) is not None:
            aliases.append(pair)
        else:
            aliases.append((i, 1))
            rows[i], limits[i] = w, (lo, hi)
    return rows, limits, aliases


def _index(signs):
    index = 0
    for s in signs:
        index = 3*index + s + 1
    return index


def _readout(rows, limits, aliases, votes, base, cues):
    totals = {j: [0]*7 for j in rows}
    pinned = list(base)
    for (j, d), v in zip(aliases, votes, strict=True):
        b = pinned if j is None else totals[j]
        for k, w in enumerate(v):
            b[k] += _sign(d)*w
    support, labels = set(), []
    for cue in cues:
        box = limits.copy()
        for x in cue:
            bounds = [(x, x)] + [box.get(i, (0, 0)) for i in range(len(aliases))]
            box = {j: _image(w, bounds) for j, w in rows.items()}
        answers = {}
        for signs in product(*(range(_sign(a), _sign(b)+1) for a, b in box.values())):
            scores = pinned.copy()
            for s, v in zip(signs, totals.values(), strict=True):
                for k, w in enumerate(v):
                    scores[k] += s*w
            answers[signs] = scores.index(max(scores))
            for i, j in enumerate(box):
                last = signs[:i] + (signs[i]-1,) + signs[i+1:]
                if last in answers and answers[last] != answers[signs]:
                    support.add(j)
        labels.append(answers)
    direct = sorted(support)
    positions = [list(rows).index(j) for j in direct]
    tables = []
    for answers in labels:
        table = ['.'] * (3**len(direct))
        for signs, a in answers.items():
            index = _index(signs[i] for i in positions)
            _check(table[index] in ('.', str(a)), 'ambiguous winner under sign projection')
            table[index] = str(a)
        tables.append(''.join(table))
    return direct, tables


def _basis(matrix):
    """Select original independent rows. Solve R = D B with exact fractions."""
    indices, pivots, decoder = [], {}, []
    for i, row in enumerate(matrix):
        v = list(map(Fraction, row))
        coeff = [Fraction(0)]*len(matrix)
        for j, (unit, expr) in pivots.items():
            scale = v[j]
            v = [a-scale*b for a, b in zip(v, unit, strict=True)]
            coeff = [a+scale*b for a, b in zip(coeff, expr, strict=True)]
        if any(v):
            j = next(k for k, a in enumerate(v) if a)
            index = len(indices)
            indices.append(i)
            unit = [a/v[j] for a in v]
            expr = [-a/v[j] for a in coeff]
            expr[index] = 1/v[j]
            pivots[j] = unit, expr
            coeff = [Fraction(k == index) for k in range(len(matrix))]
        decoder.append(coeff)
    basis = [matrix[i] for i in indices]
    terms = []
    for row, coeff in zip(matrix, decoder, strict=True):
        values = coeff[:len(indices)]
        den = lcm(*(v.denominator for v in values))
        nums = [int(den*v) for v in values]
        for k, w in enumerate(row):
            _check(_dot(nums, [b[k] for b in basis]) == w*den, 'matrix factorization')
        terms.append([den, *nums])
    return indices, basis, terms


def _validate(links, votes, base, starts, cues):
    n = len(links)
    _check(1 <= n <= 6 and len(votes) == n and len(base) == 7, 'controller dimensions')
    _check(len(starts) == 4 and len(cues) == 4, 'four starts and cue pairs required')
    _check(all(len(w) == i+2 and all(type(v) is int and -1 <= v <= 1 for v in w)
               for i, w in enumerate(links)), 'triangular synchronous links')
    _check(all(len(r) == 7 and all(type(x) is int and abs(x) <= 10**7 for x in r)
               for r in [*votes, base]), 'scores')
    _check(all(len(r) == n and all(type(x) is int and abs(x) <= 1023 for x in r)
               for r in starts), 'starting states')
    _check(all(len(r) == 2 and all(type(x) is int and 12 <= x <= 84 for x in r)
               for r in cues), 'cue bounds')


def reduce_controller(links, votes, base, starts, cues):
    """Compile a self-contained integer recurrence for a controller and its starts."""
    _validate(links, votes, base, starts, cues)
    rows, limits, aliases = _enclosure(links, starts)
    direct, tables = _readout(rows, limits, aliases, votes, base, cues)
    needed = set(direct)
    for i in reversed(rows):
        if i in needed:
            needed.update(k for k, w in enumerate(rows[i][2:]) if w)
    keep = sorted(needed)
    matrix = [[rows[i][2+j] for j in keep] for i in keep]
    indices, basis, terms = _basis(matrix)
    formula = dict(basis=basis, terms=[rows[i][:2] + t for i, t in zip(keep, terms, strict=True)],
                   read=[keep.index(j) for j in direct], decision=tables, cues=list(map(list, cues)))
    # These are sums of raw coordinates, so bounds can exceed the raw clip.
    bounds = []
    for b in basis:
        products = [[w*e for e in limits[j]] for j, w in zip(keep, b, strict=True)]
        bounds.append([sum(map(min, products)), sum(map(max, products))])
    return dict(method='rank', dimension=len(indices), coordinates=[keep[i] for i in indices],
                rows=keep, bounds=bounds, starts=[list(_project(formula, keep, h)) for h in starts],
                formula=formula)


def _project(formula, rows, h):
    values = [h[j] for j in rows]
    return tuple(_dot(b, values) for b in formula['basis'])


def _advance(formula, state, reading):
    raw = []
    for bias, sense, den, *nums in formula['terms']:
        value, rem = divmod(_dot(nums, state), den)
        _check(rem == 0, 'state outside integer image')
        raw.append(_clip(bias + sense*reading + value))
    return tuple(_dot(b, raw) for b in formula['basis']), raw


def offer(formula, state, cue_index, target):
    """Return winner and next state, with payment earned after both readings."""
    _check(target in (0, 5) and 0 <= cue_index < 4, 'offer')
    initial = state
    for x in formula['cues'][cue_index]:
        state, raw = _advance(formula, state, x)
    if 'cuts' in formula:
        pos = bisect_right(formula['cuts'], initial[0]) - 1
        _check(pos >= 0, 'state outside threshold range')
        code = formula['decision'][pos][cue_index]
    else:
        pos = _index(_sign(raw[j]) for j in formula['read'])
        code = formula['decision'][cue_index][pos]
    _check(code != '.', 'sign tuple outside cue invariant')
    a = int(code)
    price = 84 if a == target else 12 if a in (0, 5) else 48
    return a, _advance(formula, state, price)[0]


def _candidate(r, k):
    f = r['formula']
    basis = f['basis'][k]
    fixed = [i for i, w in enumerate(basis) if w]
    if any(v for i in fixed for j, v in enumerate(f['terms'][i][3:]) if j != k):
        return None
    scalar = dict(basis=[[basis[i] for i in fixed]], cues=f['cues'],
                  terms=[f['terms'][i][:3]+[f['terms'][i][3+k]] for i in fixed])
    return fixed, scalar


def _threshold(r, k, fixed, scalar, labels, method, **extra):
    ids = [r['rows'][i] for i in fixed]
    codes = [s[k] for s in r['starts']]
    # Merge adjacent reachable codes yielding the same four answers.
    scalar['cuts'], scalar['decision'] = [], []
    for z in sorted(labels):
        if not scalar['cuts'] or scalar['decision'][-1] != labels[z]:
            scalar['cuts'].append(z)
            scalar['decision'].append(labels[z])
    return dict(method=method, dimension=1, rows=ids, coordinates=[r['coordinates'][k]],
                formula=scalar, starts=[[z] for z in codes], bounds=[[min(labels), max(labels)]],
                reachable=len(labels), linear=r, **extra)


def _conditional(case, r, k, rules):
    """Prove a single predictor sufficient by inductive boxes indexed by it."""
    proposed = _candidate(r, k)
    if proposed is None:
        return None
    fixed, scalar = proposed
    f = r['formula']
    queue, pending, boxes, labels = deque(), set(), {}, {}
    codes = [s[k] for s in r['starts']]

    def merge(z, incoming):
        if z in boxes:
            previous = boxes[z]
            incoming = [(min(a, c), max(b, d)) for (a, b), (c, d) in zip(previous, incoming)]
            if incoming == previous:
                return
        boxes[z] = incoming
        if z not in pending:
            queue.append(z)
            pending.add(z)

    def advance(z, box, x):
        (nxt,), raw = _advance(scalar, [z], x)
        source = [(x, x), *box]
        out = [_image(row, source) for row in rules]
        for j, v in zip(fixed, raw, strict=True):
            _check(out[j][0] <= v <= out[j][1], 'inconsistent interval')
            out[j] = v, v
        return nxt, out

    for z, h in zip(codes, case[3], strict=True):
        merge(z, [(h[i], h[i]) for i in r['rows']])
    visits = 0
    while queue:
        z = queue.popleft()
        pending.remove(z)
        visits += 1
        if visits > 8192:
            return None
        actions = ''
        for code, (x, y) in enumerate(f['cues']):
            z1, seen = advance(z, boxes[z], x)
            z2, offered = advance(z1, seen, y)
            signs = [range(_sign(offered[j][0]), _sign(offered[j][1])+1) for j in f['read']]
            possible = {f['decision'][code][_index(s)] for s in product(*signs)}
            if len(possible) != 1:
                return None
            a = possible.pop()
            _check(a != '.', 'outside cue support')
            actions += a
            for price in ((12, 84) if a in '05' else (48,)):
                merge(*advance(z2, offered, price))
        labels[z] = actions
    return _threshold(r, k, fixed, scalar, labels, 'conditional', visits=visits)


def refine_controller(case, r):
    """Try a stronger one-coordinate proof. Retain the rank formula on failure."""
    if r['dimension'] <= 1:
        return r
    rows, _, _ = _enclosure(case[0], case[3])
    rules = [rows[i][:2] + [rows[i][2+j] for j in r['rows']] for i in r['rows']]
    for k in range(r['dimension']):
        found = _conditional(case, r, k, rules)
        if found is not None:
            return found
    return r


def _raw_offer(case, h, cue, target):
    links, votes, base, _, cues = case

    def read(raw, x):
        return tuple(_clip(_dot(w, (x, *raw[:i+1]))) for i, w in enumerate(links))

    for x in cues[cue]:
        h = read(h, x)
    scores = list(base)
    for v, effects in zip(h, votes, strict=True):
        for i, w in enumerate(effects):
            scores[i] += _sign(v)*w
    a = max(range(7), key=scores.__getitem__)
    return a, read(h, 48 if a not in (0, 5) else 12 if a != target else 84)


def verify_witnesses(case, reduced, paths):
    """Replay both histories, compare the reduced model and certify a lower bound."""
    links, _, _, starts, _ = case
    formula = reduced['formula']
    seen = {str(i): tuple(h) for i, h in enumerate(starts)}
    matched = []

    def advance(h, symbol):
        _check(symbol in '01234567', 'offer digit')
        cue, bit = divmod(int(symbol), 2)
        a, raw = _raw_offer(case, h, cue, 5*bit)
        state = _project(formula, reduced['rows'], h)
        out = offer(formula, state, cue, 5*bit)
        _check(out == (a, _project(formula, reduced['rows'], raw)), 'winner or transition mismatch')
        return a, raw

    def features(path):
        _check(path and path[0] in '0123', 'start digit')
        for n in range(1, len(path)):
            if path[:n+1] not in seen:
                seen[path[:n+1]] = advance(seen[path[:n]], path[n])[1]
        h = seen[path]
        return h + tuple(_dot(w[1:], h[:i+1]) for i, w in enumerate(links))

    for left, right, suffix in paths:
        x, y = features(left), features(right)
        matched.append({i for i, v in enumerate(x) if v == y[i]})
        l, r = seen[left], seen[right]
        _check(suffix, 'empty distinguishing word')
        for i, digit in enumerate(suffix):
            a, l = advance(l, digit)
            b, r = advance(r, digit)
            _check((a != b) == (i+1 == len(suffix)), 'invalid distinguishing word')
    for k in range(reduced['dimension']):
        for subset in combinations(range(2*len(links)), k):
            if not any(set(subset).issubset(mask) for mask in matched):
                return k
    return reduced['dimension']


def _flatten(items):
    for x in items:
        if type(x) is int:
            yield str(x)
        else:
            yield from _flatten(x)


def _enumerated(case, r, executable):
    """Fall back to the full raw graph only for open scalar hypotheses."""
    if r['dimension'] <= 1 or r['coordinate_lower'] > 1:
        return r
    rows, _, _ = _enclosure(case[0], case[3])
    for k, coordinate in enumerate(r['coordinates']):
        proposed = _candidate(r, k)
        if proposed is None:
            continue
        fixed, scalar = proposed
        line = ' '.join(_flatten([coordinate, len(case[0]), *case]))
        payload = subprocess.check_output([executable, '--closure'], input=(line+'\n').encode())
        graph = json.loads(payload)
        if graph is None:
            continue
        # The C++ predictor uses original weights. Subtract the constant
        # folded out of the retained recurrent sum by signed substitution.
        offset = rows[coordinate][0]
        labels = {q-offset: answers for q, answers, *edges in graph[1:]}
        linear = {j: v for j, v in r.items() if j not in ('witnesses', 'coordinate_lower')}
        result = _threshold(linear, k, fixed, scalar, labels, 'enumerated', raw_reachable=graph[0])
        _check(all(q in labels for q, in result['starts']), 'unrepresented start')
        for q, answers, *edges in graph[1:]:
            _check(len(edges) == 8 and len(answers) == 4, 'incomplete quotient')
            for code, dest in enumerate(edges):
                cue, bit = divmod(code, 2)
                out = offer(scalar, [q-offset], cue, 5*bit)
                _check(dest-offset in labels and out == (int(answers[cue]), (dest-offset,)),
                       'quotient transition mismatch')
        result['witnesses'] = r['witnesses']
        result['coordinate_lower'] = verify_witnesses(case, result, result['witnesses'])
        return result
    return r


def analyze(cases, executable=None, *, refine=False):
    """Reduce an ordered batch and optionally run the compiled witness.cpp."""
    cases = list(cases)
    results = [reduce_controller(*case) for case in cases]
    if refine:
        results = [refine_controller(c, r) for c, r in zip(cases, results, strict=True)]
    if executable is None:
        return results
    lines = []
    for case, r in zip(cases, results, strict=True):
        _check(1 <= r['dimension'] <= 4, 'witness search expects W32 residual cohort')
        lines.append(' '.join(_flatten([r['dimension'], len(case[0]), *case])))
    raw = subprocess.check_output([executable], input=('\n'.join(lines)+'\n').encode('ascii'))
    for case, r, line in zip(cases, results, raw.splitlines(), strict=True):
        r['witnesses'] = json.loads(line)
        r['coordinate_lower'] = verify_witnesses(case, r, r['witnesses'])
    if refine:
        return [_enumerated(c, r, executable) for c, r in zip(cases, results, strict=True)]
    return results


def scalar_size(model):
    """Enumerate reachable scalar states, then merge observational equals."""
    queue = list(dict.fromkeys(z for z, in model['starts']))
    ids = {z: i for i, z in enumerate(queue)}
    labels, edges = [], []
    for z in queue:
        row, answers = [], []
        for digit in range(8):
            action, (target,) = offer(model['formula'], [z], digit//2, 5*(digit % 2))
            if target not in ids:
                ids[target] = len(queue)
                queue.append(target)
            row.append(ids[target])
            answers.append(action)
        edges.append(row)
        labels.append(tuple(answers))
    partition = labels
    while True:
        groups, refined = {}, []
        for label, row in zip(partition, edges, strict=True):
            key = (label, *(partition[i] for i in row))
            refined.append(groups.setdefault(key, len(groups)))
        if refined == partition:
            return dict(reachable=len(queue), classes=len(groups))
        partition = refined
