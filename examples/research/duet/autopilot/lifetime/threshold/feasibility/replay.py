"""Audit both histories, center interventions and every neighboring offer."""
from itertools import product

from ..strict import margins
from . import native, scan

t, e, check = native.t, native.e, native.check


def groups(result):
    """Reuse a route only when all its assignments, food and histories agree."""
    for r in result['groups']:
        paths = {}
        for label, data in sorted(r['first'].items()):
            if label.startswith('robust/'):
                order = data['order']
                path = paths.setdefault(order, dict(order=order, food=data['food'],
                                                   final=data['final'], probes={}))
                check(path['food'] == data['food'] and path['final'] == data['final'], 'route drift')
                path['probes'][label] = data['points']
        yield from paths.values()


def assignments(route):
    expected = {}
    centers = set()
    for label, points in route['probes'].items():
        _, direction, target = label.split('/')
        middle = (0, 5) if direction == 'aligned' else (5, 0)
        if target == 'scent':
            check(len(set(p[0] for p in points)) == 1, 'stock varies')
        if target == 'stock':
            check(len(set(p[1] for p in points)) == 1, 'scent varies')
        if target in ('scent', 'stock'):
            x, y, z = [p[int(target == 'scent')] for p in points]
            check(x < y < z or x > y > z, 'unordered cue')
        actions = [middle] if target == 'single' else [(0, 0), middle, (5, 5)]
        for center, pair in zip(points, actions, strict=True):
            centers.add(tuple(center))
            for dr, dx in product((-1, 0, 1), repeat=2):
                spot = center[0]+dr, center[1]+dx
                check(expected.setdefault(spot, pair) == pair, 'conflicting requirements')
    return [(stock, cue, 3 if (stock, cue) in centers else 0, pair)
            for (stock, cue), pair in sorted(expected.items())]


def observe(exe, item, cap, route):
    person = item['person']
    strands, *_ = t.f.census.p.decode(cap)
    inputs = [person['energy'], *person['policy']]
    for side in strands:
        inputs.extend([t.f.census.p.OFFSETS.index(len(side)), *side])
    inputs.extend([*person['hidden'], len(route['order'])])
    for (stock, cue), good in zip(route['food'], route['order'], strict=True):
        inputs.extend((stock, cue, int(good)))
    probes = assignments(route)
    inputs.append(len(probes))
    for stock, cue, mode, _ in probes:
        inputs.extend((stock, cue, mode))
    return native.observe(exe, inputs)


def audit(rows, item, cap, route, tape):
    person = item['person']
    _, _, _, genes, _, _ = t.o.s.resolution(cap, person['policy'])
    n = len(route['order'])
    stream = iter(rows)

    def verify(tick, offer, state, good, silent=False):
        energy, h = state
        stock, cue = offer
        frame = tape[tick]
        check(7 <= stock <= frame['stock'] and -16 <= cue <= 127, 'unreachable offer')
        row = next(stream, None)
        check(row is not None, 'missing intervention')
        d = t.step(row, person, genes, tick, cue, stock, energy, frame['health'], h, 0, good, silent)
        check(d['fee'] == frame['fee'] and
              d['features'] == scan.features(tape, tick, energy, stock, cue), 'physical input drift')
        if d['action'] in (0, 5):
            check(d['remaining'] == frame['remaining'], 'hazard drift')
        return d

    histories, terminals, train_gaps = [], [], []
    for side in (0, 1):
        state = person['energy'], person['hidden']
        path = []
        for tick, (offer, good) in enumerate(zip(route['food'], route['order'], strict=True)):
            d = verify(tick, offer, state, int(good) ^ side)
            check(d['action'] == 5 and d['alive'] and margins(d['scores']) > 0, 'unearned harvest')
            train_gaps.append(margins(d['scores']))
            state = d['after'], d['updated']
            path.append(d['after'])
        check(path[-1] == route['final'], 'unequal terminal energy')
        histories.append(path)
        terminals.append(state)

    centers, query_gaps = [], []
    for stock, cue, last, expected in assignments(route):
        spot = [stock, cue]
        probes = []
        for i in (0, 1):
            side = [verify(n, spot, terminals[1-i if k == 2 else i], 1, silent=k == 3)
                    for k in range(last+1)]
            check(side[0]['action'] == expected[i], 'wrong terminal choice')
            query_gaps.append(margins(side[0]['scores']))
            probes.append(side)
        a, b = probes
        check(a[0]['features'] == b[0]['features'], 'different inputs')
        if last == 3:
            check(a[0] == a[1] and b[0] == b[1], 'sham failed')
            check(a[2] == b[0] and b[2] == a[0], 'exchange failed')
            check(a[3]['scores'] == b[3]['scores'], 'silence failed')
            centers.append(dict(offer=spot, actions=list(expected),
                                scores=[a[0]['scores'], b[0]['scores']], silent=a[3]['scores']))
    check(next(stream, None) is None and min(query_gaps) >= 4, 'extra row or insufficient margin')
    return dict(order=route['order'], balances=histories, train_margin=min(train_gaps),
                query_margin=min(query_gaps), centers=centers, decisions=len(rows),
                sha256=e.digest(e.emit(rows)))


def reconstruct(item, cap, route, tape):
    """Regenerate selected native rows from the shared physical tape and strands.

    All recorded interventions, including silencing, selected rest or gather.
    An action requiring another site would invalidate this compact reconstruction.
    """
    p = item['person']
    _, _, _, genes, _, _ = t.o.s.resolution(cap, p['policy'])
    n = len(route['order'])
    rows = []

    def step(state, tick, offer, good, silent=False):
        energy, hidden = state
        stock, cue = offer
        f = scan.features(tape, tick, energy, stock, cue)
        memory = [0]*7 if silent else scan.private(hidden, genes)
        scores = t.o.s.source.dot(p['policy'], f, memory)
        action = scores.index(max(scores))
        check(action in (0, 5), 'unmodelled reference action')
        intake = int(action == 5)*(14*good-7)
        frame = tape[tick]
        after = energy + intake - int(action != 0) - frame['fee']
        check(after > 0 and frame['remaining'] > 0, 'unmodelled terminal event')
        updated = e.next_hidden(genes, hidden, after)
        rows.append([tick, 1, tick, 0, 0, cue, good, stock, action, energy, frame['fee'],
                     0, intake, after, frame['health'], frame['remaining'], 1, frame['terrain'],
                     *hidden, *updated, *f, *scores])
        return after, updated

    states = []
    for side in (0, 1):
        state = p['energy'], p['hidden']
        for j, food in enumerate(route['food']):
            state = step(state, j, food, int(route['order'][j]) ^ side)
        states.append(state)
    for stock, cue, last, _ in assignments(route):
        for i in (0, 1):
            for mode in range(last+1):
                step(states[1-i if mode == 2 else i], n, (stock, cue), 1, silent=mode == 3)
    return rows
