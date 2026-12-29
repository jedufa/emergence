"""Private-state transfer before the full remaining common sequence."""
from collections import Counter, defaultdict
from itertools import combinations

from . import model as m, query as q, scoring as s

ARMS = ('untouched', 'sham', 'peer', 'zero')
COLUMNS = ('boundary', 'age', 'delay', 'arm', 'law', 'assigned', 'missing', 'correct',
           'delta', 'alive', 'to_rest', 'to_gather', 'rest', 'gather')


def edges(complete):
    found = []
    for a, b in combinations(sorted(complete), 2):
        ix = [i for i in range(10) if a[i] != b[i]]
        if len(ix) == 2 and ix[1] == ix[0]+1 and ix[1] < 8:
            left, right = sorted((a, b), key=lambda o: o[1::2].count('1'))
            found.append((left, ix[1]+1, right))
    return sorted(found)


def pair(tape, policy, genes, log, design, complete, a, split, b):
    log.emit('pair', int(a, 2), int(b, 2), split)
    start = (16, (0, -18))

    def eat(state, tick, good):
        cap = tape[tick]['stock']
        stock = cap if tick == 10 else min(75, cap)
        return m.step(tape, policy, genes, log, tick, state, stock, 40, good)

    initial = []
    for order in (a, b):
        state = start
        for i in range(split):
            d = eat(state, i, int(order[i]))
            m.check(d.action == m.GATHER and d.alive, 'unearned prefix')
            state = (d.after, d.hidden)
        initial.append(state)
    m.check(initial[0][0] == initial[1][0] and a[split:] == b[split:], 'transfer mismatch')
    branches = {}
    for side in range(2):
        energy, own = initial[side]
        peer = initial[1-side][1]
        for j, hidden in enumerate((own, own, peer, (0, 0))):
            state = energy, hidden
            log.emit('branch', side, j)
            history, queries, status = [], {}, 'C'
            for i, good in enumerate(map(int, a[split:]+'1'), start=split):
                d = eat(state, i, good)
                history.append(d)
                if d.action != m.GATHER or not d.alive:
                    status = ('R' if d.alive else 'D') + str(i+1)
                    break
                state = d.after, d.hidden
                age = i+1
                if age >= 10:
                    balances = complete[(a, b)[side]].balances[:split]+tuple(x.after for x in history)
                    p = m.Path('C', *state, balances, {})
                    q.terminal(tape, policy, genes, log, p, 'cross', design[age]['cross'], 0)
                    queries[age] = p.queries['cross', 0]
            branches[side, ARMS[j]] = (history, queries, status)
    for side in range(2):
        ref = branches[side, 'untouched']
        m.check(ref == branches[side, 'sham'] == branches[1-side, 'peer'], 'transfer trajectory')
        original = complete[(a, b)[side]]
        m.check(ref[1][10] == original.queries['cross', 0] and
                ref[1][11] == original.extra.queries['cross', 0], 'unaltered query drift')
    m.check(branches[0, 'zero'] == branches[1, 'zero'], 'residual difference after reset')
    for age in (10, 11):
        inputs = {v[1][age]['intact', 0].features for v in branches.values() if age in v[1]}
        m.check(len(inputs) == 1, 'present inputs differ')
    return initial, branches


def accumulate(cells, branches, crossing, split, a, b):
    for (side, arm), (_, queries, _) in branches.items():
        parity = m.phase((a, b)[side])
        m.check(abs(parity) == 1, 'unexpected tie')
        for age in (10, 11):
            for law, good in (('even', int(parity > 0)), ('odd', int(parity < 0))):
                for lag in (age-split, 'all'):
                    cell = cells[crossing, age, lag, arm, law]
                    cell['assigned'] += 1
                    if age not in queries:
                        cell['missing'] += 1
                        continue
                    d = queries[age]['intact', good]
                    old = branches[side, 'untouched'][1][age]['intact', good]
                    cell[s.direction(old.action, d.action)] += 1
                    cell['correct'] += int(d.action == m.GATHER*good)
                    cell['delta'] += d.after-(6 if age == 10 else 12)
                    cell['alive'] += int(d.alive)


def run(tape, policy, genes, stream, design, complete):
    cells, receipts, totals = defaultdict(Counter), [], Counter()
    longest = None
    for a, split, b in edges(complete):
        log = m.Transcript(stream)
        initial, branches = pair(tape, policy, genes, log, design, complete, a, split, b)
        crossing = 'cross' if m.phase(a) != m.phase(b) else 'same'
        accumulate(cells, branches, crossing, split, a, b)
        totals[crossing] += 1
        totals['decisions'] += log.decisions
        totals['motor_ties'] += log.ties
        status = '/'.join(row[2] for row in branches.values())
        receipts.append((a, b, split, *[x[1][1] for x in initial], crossing, status,
                         log.decisions, log.sha.hexdigest()))
        if crossing == 'cross' and (longest is None or split < longest['age']):
            longest = dict(age=split, orders=[a, b], before=initial, arms={})
            for (side, arm), (history, queries, _) in branches.items():
                longest['arms'][str(side)+'/'+arm] = dict(
                    hidden=[d.hidden[1] for d in history],
                    energy=[d.after for d in history],
                    scores={age: query['intact', 0].scores for age, query in queries.items()})
    rows = [(*key, *(value[c] for c in COLUMNS[5:])) for key, value in cells.items()]
    return dict(totals=totals, longest=longest), receipts, sorted(rows, key=str)
