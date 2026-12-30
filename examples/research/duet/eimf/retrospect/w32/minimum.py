"""Minimum numbers of *selected W32 coordinates* for detached choice.

The catalog supplies the previously proved bounds. Reconstruct the cases where
they differ, produce upper certificates, and replay separating histories with
the original integer semantics. This is a read-only CPU analysis.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from struct import Struct
import subprocess
from tempfile import TemporaryDirectory

from ...records import encode, load, loads, require, unseal
from . import archive, discover, reduction as r, scalar


CAP = 750_000
PAIR = Struct('<hh4B16h')


def _mask(rows):
    return sum(1 << i for i in rows)


def _run(exe, mode, case, cap, extra=(), decisions=()):
    r._validate(*case)
    table = exe.parent / 'lookup'
    data = r._flatten([cap, len(case[0]), *case, *extra])
    line = ' '.join([*data, *decisions]) + '\n'
    out = subprocess.check_output([exe, mode, table], input=line.encode('ascii'))
    return loads(out), table


def _feature(case, h, i):
    links = case[0]
    if i < len(links):
        return h[i]
    j = i - len(links)
    return r._dot(links[j][1:], h[:j+1])


@dataclass
class Rule:
    """An executable description. Only use its own starts and their successors."""
    case: tuple
    model: dict
    method: str
    coordinates: tuple
    table: dict
    context: tuple = ()
    dropped: int | None = None
    first: list | None = None
    lift: list | None = None

    def project(self, h):
        if self.method == 'rank':
            return r._project(self.model['formula'], self.model['rows'], h)
        return tuple(_feature(self.case, h, i) for i in self.coordinates)

    def offer(self, state, cue, target):
        require(cue in range(4) and target in (0, 5), 'invalid offer')
        formula = self.model['formula']
        if self.method == 'rank':
            return r.offer(formula, state, cue, target)
        if self.first is not None or self.lift is not None:
            x, y = formula['cues'][cue]
            if self.first is not None:
                u = [r._clip(b + s*x + r._dot(w, state)) for b, s, *w in self.first]
            else:
                u = [_lift_value(term, state) for term in self.lift]
            z = tuple(r._dot(row, u) for row in formula['basis'])
            if self.lift is not None:
                z, _ = r._advance(formula, z, x)
            z, u = r._advance(formula, z, y)
        elif self.method == 'quotient':
            row = self.table[tuple(state)]
            pos = 4 + 2*(2*cue + target//5)
            return row[cue], row[pos:pos+2]
        else:
            # The interval proof allows the lower endpoint as a representative.
            values = dict(zip(self.coordinates, state, strict=True))
            key = tuple(values[i] for i in self.context)
            values[self.dropped] = self.table[key][0]
            z = r._project(formula, self.model['rows'], values)
            for x in formula['cues'][cue]:
                z, u = r._advance(formula, z, x)
        code = r._index(r._sign(u[j]) for j in formula['read'])
        a = int(formula['decision'][cue][code])
        price = 84 if a == target else 12 if a in (0, 5) else 48
        z, raw = r._advance(formula, z, price)

        def coordinate(i):
            n = len(self.case[0])
            j = self.model['rows'].index(i % n)
            if i < n:
                return raw[j]
            bias, _, den, *coeff = formula['terms'][j]
            value, rem = divmod(r._dot(coeff, z), den)
            require(rem == 0, 'nonintegral recurrent sum')
            return bias + value

        return a, tuple(map(coordinate, self.coordinates))


def _lift_value(term, state):
    if isinstance(term, dict):
        z = state[term['axis']]
        return term['bias'] + term['weight']*z + term['sign']*r._sign(z)
    return r._clip(term[0] + r._dot(term[1:], state))


def _sign_rule(axis, pairs):
    """Fit b + w*z + v*sign(z). Require agreement at every observed pair."""
    values = dict(pairs)
    if 0 not in values or len(values) != len(pairs) or len(values) < 2:
        return None
    bias = values[0]
    z = min(k for k in values if k)
    for weight in (0, 1, -1, 2, -2):
        v = (values[z] - bias - weight*z)*r._sign(z)
        if all(y == bias + weight*x + v*r._sign(x) for x, y in pairs):
            return dict(axis=axis, bias=bias, weight=weight, sign=v)
    return None


def _small_lift(rule, explored):
    """For small graphs, check exact raw reconstruction one coordinate at a time."""
    if explored > 4096:
        return None
    todo, seen = list(map(tuple, rule.case[3])), set()
    while todo:
        h = todo.pop()
        if h in seen:
            continue
        seen.add(h)
        require(len(seen) <= explored, 'raw traversal overflow')
        key = rule.project(h)
        for digit in range(8):
            cue, target = digit//2, (digit % 2)*5
            a, raw = r._raw_offer(rule.case, h, cue, target)
            require(rule.offer(key, cue, target) == (a, rule.project(raw)), 'raw quotient mismatch')
            todo.append(raw)
    require(len(seen) == explored, 'raw traversal count')
    lift = []
    for i in rule.model['rows']:
        if i in rule.coordinates:
            lift.append([0, *(int(j == i) for j in rule.coordinates)])
            continue
        for axis in (0, 1):
            pairs = {(rule.project(h)[axis], h[i]) for h in seen}
            term = _sign_rule(axis, pairs)
            if term is not None:
                lift.append(term)
                break
        else:
            return None
    return lift


def _lifts(case, coordinates, keep):
    """Test simple clipped boundary values when the selected axes are both raw."""
    n = len(case[0])
    missing = [i for i in keep if i not in coordinates]
    if max(coordinates) >= n or len(missing) > 2:
        return
    proposal = [[0]*4 for _ in range(n)]
    for i in coordinates:
        proposal[i] = [0, 0, *(int(i == j) for j in coordinates)]
    choices = [(b, 0, u, v) for b in (0, -1023, 1023)
               for u, v in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
    for selected in product(choices, repeat=len(missing)):
        terms = proposal.copy()
        for i, t in zip(missing, selected, strict=True):
            terms[i] = list(t)
        yield terms


def _completions(case, coordinates, keep, rows):
    """Propose clipped affine first readings in the two retained coordinates."""
    n = len(case[0])
    if not all(i % n in keep for i in coordinates):
        return
    axes, biases = [], []
    for i in coordinates:
        if i < n:
            axes.append([int(i == j) for j in range(n)])
            biases.append(0)
        else:
            axes.append(rows[i-n][2:])
            biases.append(rows[i-n][0])
    indices, _, terms = r._basis(axes + [rows[i][2:] for i in keep])
    if indices[:2] != [0, 1]:
        return
    first = [[0]*4 for _ in range(n)]
    missing = []
    for i, (den, a, b, *rest) in zip(keep, terms[2:], strict=True):
        if den != 1 or any(rest):
            missing.append(i)
        else:
            bias, sense = rows[i][:2]
            first[i] = [bias - a*biases[0] - b*biases[1], sense, a, b]
    # The grammar is intentionally small. An unsuccessful fit keeps the table.
    if len(missing) > 4:
        return
    base = (0, -1023, 1023)
    if len(missing) == 1:
        choices = list(product(base, (0, -1, 1), (0, -1, 1, -2, 2), (0, -1, 1, -2, 2)))
        choices.sort(key=lambda t: (sum(v != 0 for v in t), abs(t[2])+abs(t[3])))
    else:
        choices = [(b, 0, 0, 0) for b in base] + [(0, 0, x, y)
                                                   for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    for selected in product(choices, repeat=len(missing)):
        proposal = first.copy()
        for i, term in zip(missing, selected, strict=True):
            proposal[i] = list(term)
        yield proposal


def _shortcut(rule, exe, rows, before=False):
    n, keep = len(rule.case[0]), rule.model['rows']
    proposals = (list(_lifts(rule.case, rule.coordinates, keep)) if before else
                 list(_completions(rule.case, rule.coordinates, keep, rows)))
    if not proposals:
        return None
    formula = rule.model['formula']
    direct = [keep[j] for j in formula['read']]
    rules = [rows.get(j, [0]*(n+2)) for j in range(n)]
    extra = [*rule.coordinates, int(before), len(proposals), proposals, rules, len(direct), direct]
    index, _ = _run(exe, 'shortcut', rule.case, len(rule.table), extra, formula['decision'])
    if index is not None:
        terms = [proposals[index][j] for j in keep]
        if before:
            return [[b, u, v] for b, _, u, v in terms]
        return terms
    return None


def _read_table(file, keys, width, layout):
    data = file.read_bytes()
    require(len(data) == keys*layout.size, 'table length mismatch')
    rows = {line[:width]: line[width:] for line in layout.iter_unpack(data)}
    require(len(rows) == keys, 'duplicate table key')
    return rows


def _check_graph(rule):
    """Check all quotient targets, reachability and cue labels, independent of BFS order."""
    seen = set()
    todo = [rule.project(h) for h in rule.case[3]]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        require(key in rule.table, 'missing quotient state')
        row = rule.table[key]
        require(all(0 <= v < 7 for v in row[:4]), 'invalid winner')
        for j in range(4, 20, 2):
            nxt = row[j:j+2]
            if nxt not in seen:
                todo.append(nxt)
    require(len(seen) == len(rule.table), 'unreachable quotient key')


def _contexts(rows, keep):
    """A discarded row must have no outgoing edge into the rest of the model."""
    for dropped in keep:
        retained = tuple(i for i in keep if i != dropped)
        if any(rows[i][2+dropped] for i in retained):
            continue
        ancestors = {dropped}
        for i in reversed(keep):
            if i in ancestors:
                ancestors.update(j for j in keep if rows[i][2+j])
        parents = tuple(i for i in retained if i in ancestors)
        for context in dict.fromkeys((parents, retained)):
            if context:
                yield dropped, retained, context


def _check_interval(rule, rows):
    """Independently check the entire inductive table using Python integers."""
    d, context = rule.dropped, rule.context
    keep, formula = rule.model['rows'], rule.model['formula']
    known = (*context, d)
    require(set(known) <= set(keep) and d not in context, 'context indices')
    require(all(i == d or not rows[i][2+d] for i in keep), 'discarded row feeds a retained row')
    require(all(not rows[i][2+j] for i in known for j in keep if j not in known),
            'interval context omits a parent')
    for h in rule.case[3]:
        key = tuple(h[i] for i in context)
        require(key in rule.table and rule.table[key][0] <= h[d] <= rule.table[key][1],
                'missing interval start')

    # Each retained coordinate is exact. Only d carries an interval.
    rules = [(rows[i][0], rows[i][1], [(k, rows[i][2+j]) for k, j in enumerate(context)
                                       if rows[i][2+j]]) for i in known]
    diagonal = rows[d][2+d]
    full = context == rule.coordinates
    read = [known.index(keep[j]) for j in formula['read']] if full else []
    prices = [sorted({price for a in decisions if a != '.'
                      for price in ((12, 84) if a in '05' else (48,))})
              for decisions in formula['decision']]

    def advance(key, lo, hi, x):
        out = []
        for bias, sense, terms in rules:
            y = bias + sense*x
            for k, w in terms:
                y += w*key[k]
            out.append(y)
        y = out.pop()
        a, b = r._clip(y + diagonal*lo), r._clip(y + diagonal*hi)
        return tuple(map(r._clip, out)), min(a, b), max(a, b)

    # Can a constant in the discarded slot after the first cue reading
    # reproduce all choices? Try it on every key, including widened ranges.
    constants = [0, -1023, 1023]
    for key, (lo, hi) in rule.table.items():
        require(-1023 <= lo <= hi <= 1023, 'invalid interval')
        for cue, (x, y) in enumerate(formula['cues']):
            u, low, high = advance(key, lo, hi, x)
            z, a, b = advance(u, low, high, y)
            bias, sense, terms = rules[-1]
            offset = bias + sense*y + sum(w*u[k] for k, w in terms)
            if full:
                signs = list(map(r._sign, z))
                decisions = [formula['decision'][cue][r._index(
                    signs[j] if j < len(z) else s for j in read)] for s in (-1, 0, 1)]
                winners = set(decisions[1+r._sign(a):2+r._sign(b)])
                require(len(winners) == 1 and '.' not in winners, 'ambiguous winner')
                winner = winners.pop()
                earned = (12, 84) if winner in '05' else (48,)
                constants = [v for v in constants if decisions[1+r._sign(offset + diagonal*v)] == winner]
            else:
                require(r._sign(a) == r._sign(b), 'ambiguous omitted sign')
                earned = prices[cue]
                constants = [v for v in constants if r._sign(offset + diagonal*v) == r._sign(a)]
            for p in earned:
                dest, low, high = advance(z, a, b, p)
                require(dest in rule.table, 'missing interval successor')
                left, right = rule.table[dest]
                require(left <= low <= high <= right, 'interval not closed')
    if constants:
        return [[constants[0], 0, *([0]*len(rule.coordinates))] if i == d else
                [*rows[i][:2], *(rows[i][2+j] for j in rule.coordinates)] for i in keep]
    return None


def _audit_decoder(rule):
    """Optional independent evaluation of all quotient edges with Python integers."""
    require(rule.method == 'quotient' and (rule.first or rule.lift), 'compact quotient required')
    for key, row in rule.table.items():
        for code in range(8):
            cue, target = code//2, 5*(code % 2)
            expected = row[cue], row[4+2*code:6+2*code]
            require(rule.offer(key, cue, target) == expected, 'compact decoder mismatch')


def _check_examples(rule):
    # Exercise the decoded evaluator against both raw and pinned rank formulas.
    case, model = rule.case, rule.model
    current = set(map(tuple, case[3]))
    for _ in range(2):
        upcoming = set()
        for h in sorted(current):
            state = rule.project(h)
            z = r._project(model['formula'], model['rows'], h)
            for code in range(8):
                cue, target = code//2, 5*(code % 2)
                a, raw = r._raw_offer(case, h, cue, target)
                require(rule.offer(state, cue, target) == (a, rule.project(raw)), 'decoder mismatch')
                require(r.offer(model['formula'], z, cue, target) ==
                        (a, r._project(model['formula'], model['rows'], raw)), 'rank mismatch')
                upcoming.add(raw)
        current = upcoming


def _solve(case, model, exe, cap=CAP):
    """Close the gap from two to three or four. Reject any unresolved bound."""
    n = len(case[0])
    keep, formula = model['rows'], model['formula']
    previous = model['witnesses']
    require(model['coordinate_lower'] == 2 < model['dimension'] <= 4, 'expected an open W32 case')
    graph, file = _run(exe, 'graph', case, cap)
    paths = graph.pop('witnesses')
    lower = r.verify_witnesses(case, model, previous+paths)
    evidence = dict(search=graph, witnesses=paths)
    rule = None
    if 'coordinates' in graph:
        require(graph['complete'], 'incomplete raw traversal')
        lookup = _read_table(file, graph['keys'], 2, PAIR)
        rule = Rule(case, model, 'quotient', tuple(graph['coordinates']), lookup)
        _check_graph(rule)
        rows = r._enclosure(case[0], case[3])[0]
        rule.first = _shortcut(rule, exe, rows)
        if rule.first is None:
            rule.lift = _shortcut(rule, exe, rows, before=True) or _small_lift(rule, graph['explored'])
        evidence.update(table_sha256=archive.digest(file), keys=len(lookup))
    elif lower < model['dimension'] and len(keep) == lower+1:
        rows = r._enclosure(case[0], case[3])[0]
        direct = [keep[j] for j in formula['read']]
        rules = [rows.get(j, [0]*(n+2)) for j in range(n)]
        for dropped, retained, context in _contexts(rows, keep):
            extra = [_mask(keep), _mask(context), dropped, rules, len(direct), direct]
            box, file = _run(exe, 'interval', case, cap, extra, formula['decision'])
            if box:
                layout = Struct('<' + 'h'*(len(context)+2))
                lookup = _read_table(file, box['keys'], len(context), layout)
                rule = Rule(case, model, 'interval', retained, lookup, context, dropped)
                rule.first = _check_interval(rule, rows)
                evidence.update(table_sha256=archive.digest(file), dropped=dropped,
                                context=list(context), **box)
                break
            if context == retained:
                samples, _ = _run(exe, 'extrema', case, cap, [_mask(context), dropped])
                paths.extend(samples['witnesses'])
                evidence.setdefault('extrema', []).append(dict(dropped=dropped, samples=samples['explored']))
                lower = r.verify_witnesses(case, model, previous+paths)
                if lower == model['dimension']:
                    break
    if rule is None:
        rule = Rule(case, model, 'rank', tuple(n+i for i in model['coordinates']), {})
    require(lower == len(rule.coordinates), 'minimum unresolved within the search cap')
    if rule.first is not None:
        evidence['first'] = rule.first
    if rule.lift is not None:
        evidence['lift'] = rule.lift
    _check_examples(rule)
    evidence.update(method=rule.method, minimum=lower, coordinates=list(rule.coordinates),
                    starts=[list(rule.project(h)) for h in case[3]])
    return rule, evidence


def _catalog(file):
    source = unseal(load(file), 'retrospect.w32')
    discover.find(source, limit=1)
    return source['catalog']


def _replay(entry, formulas, people):
    key = entry['origin'], entry['uid']
    case = discover.replay_case(scalar.Replay(people[key]))
    model = dict(entry['model'], formula=formulas[entry['id']])
    if model['method'] == 'rank':
        expected = r.reduce_controller(*case)
        require(encode({k: model[k] for k in expected}) == encode(expected), 'rank source mismatch')
    low = r.verify_witnesses(case, model, model['witnesses'])
    require(low == model['coordinate_lower'] <= model['dimension'], 'prior lower bound mismatch')
    return case, model


def _work(name):
    work = Path(name).resolve()
    require(not work.is_relative_to(archive.ROOT), 'choose a temporary directory outside the checkout')
    return work


def evaluator(file, origin, uid):
    """Regenerate an executable minimum rule for one of the catalog's open cases."""
    catalog = _catalog(file)
    entries = [c for c in catalog['cases'] if (c['origin'], c['uid']) == (origin, uid)]
    require(len(entries) == 1 and entries[0]['first_pass'] == 'unknown', 'outside the residual set')
    with TemporaryDirectory() as name:
        work = _work(name)
        case, model = _replay(entries[0], catalog['formulas'], discover.prepare(work))
        rule, _ = _solve(case, model, discover.compile_helper(work, 'minimum'))
        if rule.first is not None or rule.lift is not None:
            rule.table.clear()
        return rule


def build(file, *, audit_decoder=False):
    """Continue the reviewed W32 catalog. Counts are consequences of the proofs."""
    catalog = _catalog(file)
    widths, resolved = [], []
    replayed = 0
    with TemporaryDirectory() as name:
        work = _work(name)
        people = discover.prepare(work)
        exe = discover.compile_helper(work, 'minimum')
        for c in catalog['cases']:
            require(any(s and s['actions'][-1][0] != s['actions'][-1][1] for s in c['splits']),
                    'zero-coordinate exclusion missing')
            if c['first_pass'] != 'unknown':
                # The pinned scalar proof already supplies the matching upper bound.
                require(c['model']['dimension'] == 1, 'expected reviewed scalar')
                widths.append(1)
                continue
            case, model = _replay(c, catalog['formulas'], people)
            replayed += len(model['witnesses'])
            if model['coordinate_lower'] == model['dimension']:
                widths.append(model['dimension'])
                continue
            rule, info = _solve(case, model, exe)
            if audit_decoder and rule.method == 'quotient':
                _audit_decoder(rule)
            widths.append(info['minimum'])
            resolved.append(dict(origin=c['origin'], uid=c['uid'], family=c['family'],
                                 rank_id=c['id'], previous_upper=model['dimension'], **info))
            del rule
    summary = dict(members=len(widths), minima=discover.histogram(widths),
                   newly_resolved=len(resolved),
                   new_minima=discover.histogram(c['minimum'] for c in resolved),
                   methods=dict(sorted(Counter(c['method'] for c in resolved).items())),
                   affine_first_readings=sum('first' in c for c in resolved),
                   boundary_completions=sum('lift' in c for c in resolved),
                   old_witnesses_checked=replayed,
                   new_witnesses_checked=sum(len(c['witnesses']) for c in resolved),
                   raw_states_closed=sum(c['search']['explored'] for c in resolved
                                         if c['method'] == 'quotient'),
                   quotient_keys=sum(c['keys'] for c in resolved if c['method'] == 'quotient'),
                   interval_keys=sum(c['keys'] for c in resolved if c['method'] == 'interval'))
    return dict(backend='cpu', panel=discover.PANEL, catalog_sha256=discover.REFERENCE,
                scope='Minimum selected raw rows or recurrent input sums that determine all future '
                      'winning actions from the four W32 starts at offer boundaries. Fixed cues, '
                      'scores and earned feedback. No claim for unrestricted encodings or living worlds.',
                cap=CAP, summary=summary, cases=resolved)


def verify(file, receipt, *, audit_decoder=False):
    """Reject edits even when an envelope was resealed after the change."""
    expected = unseal(load(receipt), 'retrospect.minimum')
    rebuilt = build(file, audit_decoder=audit_decoder)
    require(encode(rebuilt) == encode(expected), 'minimum proof replay mismatch')
