"""One fixed design for both aligned and inverse examples from donor 169945."""
from itertools import product

from . import native, replay, scan

check, e, t = native.check, native.e, native.t
UID = 169945
SEED = 1782119077
STUDY = {'101010': 'aligned', '01101010': 'aligned', '01010110': 'inverse'}
MOTOR = (0, -2, 0, 0, 1, -1, 0)
NEIGHBORS = tuple(product((-1, 0, 1), repeat=2))


def intersections(sets):
    return set.intersection(*sets)


def safe(offers):
    return {(r, x) for r, x in offers
            if all((r+dr, x+dx) in offers for dr, dx in NEIGHBORS)}


def grid(tape, policy, energy, tick, h, goals):
    """Direct all-seven comparison at every point, checked against interval masks."""
    domain = tape[tick]
    slopes = policy[8::16]
    result = {k: set() for k in goals}
    for stock in range(7, domain['stock']+1):
        inputs = scan.features(tape, tick, energy, stock, 0)
        base = [sum(w*x for w, x in zip(policy[16*k:16*k+16], inputs, strict=True))
                + 96*e.sign(h)*MOTOR[k] for k in range(7)]
        masks = {k: 0 for k in goals}
        for cue in range(-16, 128):
            scores = [b+m*cue for b, m in zip(base, slopes, strict=True)]
            k = scores.index(max(scores))
            if k in result and replay.margins(scores) >= 4:
                result[k].add((stock, cue))
                masks[k] |= 1 << (cue+16)
        for k in goals:
            check(masks[k] == scan.winners(base, slopes, k, 4), 'grid or interval error')
    return result


def trajectories(item, cap, tape):
    person = item['person']
    _, _, _, genes, _, _ = t.o.s.resolution(cap, person['policy'])
    check(item['seed'] == SEED and person['uid'] == UID and person['energy'] == 16 and
          person['hidden'] == [0, -18], 'donor identity')
    check(genes[0] == genes[9] == genes[19] == 0 and
          genes[10] < 0 and genes[21] < 0 and tuple(genes[12:19]) == MOTOR, 'circuit changed')
    acquisitions, q, states = [], [], {}
    for order, direction in STUDY.items():
        sides, paths = [], []
        for i in (0, 1):
            energy, h, count, trace = 16, -18, 0, []
            for j, bit in enumerate(order):
                available = grid(tape, person['policy'], energy, j, h, (5,))[5]
                acquisitions.append(available)
                good = int(bit) ^ i
                energy += 6 if good else -8
                count += good if j % 2 else 0
                next_h = -energy-h
                check(energy > 0 and e.next_hidden(genes, [0, h], energy) == [0, next_h],
                      'clipping, death or recurrence drift')
                h = next_h
                if j % 2:
                    check(h == -18+8*((j+1)//2)-14*count, 'alternating sum mismatch')
                trace.append([energy, h])
            paths.append(trace)
            sides.append(grid(tape, person['policy'], energy, len(order), h, (0, 5)))
        states[order] = paths
        a, b = sides if direction == 'aligned' else sides[::-1]
        q.append((a[0] & b[0], a[0] & b[5], a[5] & b[5]))
    for x, y in zip(states['01101010'], states['01010110'], strict=True):
        check([s[0] for s in x[-3:]] == [s[0] for s in y[-3:]] and x[-1][1] != y[-1][1],
              'missing matched suffix')
    food = safe(intersections(acquisitions))
    offers = [safe(intersections(sets)) for sets in zip(*q, strict=True)]
    return food, offers, states


def select(food, offers):
    feeders = {}
    for r, x in sorted(food):
        feeders.setdefault(r, x)
    choices = []
    total = 0
    for stock in sorted(set(r for r, _ in offers[1])):
        columns = [sorted(x for r, x in pairs if r == stock) for pairs in offers]
        for triple in product(*columns):
            rest, middle, gather = triple
            if not (rest < middle < gather or rest > middle > gather):
                continue
            total += 1
            if not food:
                continue
            dev = [abs(a-b) for a, b in zip(sorted(triple), (-16, 0, 16), strict=True)]
            rank = (stock not in feeders, max(dev), sum(dev), abs(stock-32), stock, triple)
            if not choices or rank < choices[0]:
                choices = [rank]
    counts = dict(feeders=len(food), triples=total, centers=list(map(len, offers)))
    if not choices:
        return counts, None
    separate, dist, total_dist, _, stock, triple = choices[0]
    train = min(feeders) if separate else stock
    return counts, dict(separate_stock=separate, worst_deviation=dist, total_deviation=total_dist,
                        feeder=[train, feeders[train]], points=[[stock, x] for x in triple])


def calculate(item, cap, tape, earlier):
    examples = {d['order']: label.split('/')[1] for group in earlier['groups']
                for label, d in group['first'].items() if label.endswith('/scent')}
    check(examples == STUDY, 'selected examples changed')
    food, offers, states = trajectories(item, cap, tape)
    counts, design = select(food, offers)
    return dict(seed=item['seed'], uid=UID, counts=counts, design=design, states=states)


def routes(result):
    plan = result['design']
    if not plan:
        return
    r, x = plan['feeder']
    for order, direction in STUDY.items():
        for dr, dx in NEIGHBORS:
            label = 'robust/'+direction+'/scent'
            yield dict(order=order, food=[[r+dr, x+dx]]*len(order), final=16-len(order),
                       probes={label: plan['points']})


def audit(rows, item, cap, route, tape, result):
    verified = replay.audit(rows, item, cap, route, tape)
    check(verified['train_margin'] >= 4, 'training margin')
    n = len(route['order'])
    states = result['states'][route['order']]
    for side in (0, 1):
        for tick, (energy, h) in enumerate(states[side]):
            step = e.unpack(rows[side*n+tick], 2)
            check(step['after'] == energy and step['updated'] == [0, h], 'native recurrence')
    for center in verified['centers']:
        for side, scores in enumerate(center['scores']):
            sign = e.sign(states[side][-1][1])
            expected = [x+96*sign*m for x, m in zip(center['silent'], MOTOR, strict=True)]
            check(scores == expected, 'alternating model readout')
    return verified
