"""Exact reachability in the artificial code space and transfer ledgers."""
import argparse
from collections import Counter, deque
from fractions import Fraction
import json

from .ledger import (HERE, EVALUATIONS, choice, optimize, require, schedules)


def neighbors(u):
    for i in range(12):
        yield u ^ (1 << i)


def reachable(scores, flat):
    """Reverse BFS. Successor pointers always reduce distance by one."""
    best = max(scores)
    nxt = {u: None for u, s in enumerate(scores) if s == best}
    todo = deque(nxt)
    while todo:
        v = todo.popleft()
        for u in neighbors(v):
            if u not in nxt and (scores[u] < scores[v] or flat and scores[u] == scores[v]):
                nxt[u] = v
                todo.append(u)
    path = []
    u = 0 if 0 in nxt else None
    while u is not None:
        a, t = divmod(u, 256)
        path.append([a, t, scores[u]])
        u = nxt[u]
    return dict(starts=len(nxt), from_zero=path)


def walk(scores):
    """Absorption probability for a uniformly chosen improving edge."""
    best = max(scores)
    prob = {}
    local = 0
    for u in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        better = [v for v in neighbors(u) if scores[v] > scores[u]]
        if not better:
            prob[u] = Fraction(int(scores[u] == best))
            local += int(scores[u] < best)
        else:
            prob[u] = sum(prob[v] for v in better) / len(better)
    strict = reachable(scores, False)
    require(strict['starts'] == sum(x > 0 for x in prob.values()), 'reachability drift')
    mean = sum(prob.values()) / len(prob)
    return dict(strict=strict, neutral_allowed=reachable(scores, True),
                lower_no_better_neighbor=local, uniform_improvement_probability=round(float(mean), 9),
                zero_probability=round(float(prob[0]), 9),
                always_optimal=sum(x == 1 for x in prob.values()))


def play(a, t, lifetime):
    """Independent scalar playback. No physical target enters a lookup."""
    h, net, gathers, changes, gains, masked = 0, 0, 0, 0, 0, 0
    correct, sizes = [0]*3, [0]*3
    for cue, good, block, desired, phase, _ in lifetime:
        i = 2*h + cue
        take = (a >> i) & 1
        delta = -1 - take + (6 if good else -6)*take
        next_h = (t >> (2*i + int(delta > 0 and not block))) & 1
        changes += next_h != h
        h = next_h
        gathers += take
        net += delta
        gains += delta > 0
        correct[phase] += take == desired
        sizes[phase] += 1
        masked += block
    require(net == 12*gains - 7*gathers - len(lifetime), 'ledger')
    return dict(ticks=sum(sizes), net=net, gathers=gathers, gains=gains, changes=changes,
                masked=masked, correct=sum(correct), **{f'phase{i}': n for i, n in enumerate(correct)})


def transfer(winners):
    out = {}
    for domain in ('training', *EVALUATIONS):
        assignments = list(schedules(domain))
        require(len(assignments) == (32 if domain == 'training' else 256), 'missing assignment')
        sizes = Counter(event[4] for l in assignments for event in l)
        table, ledgers = {}, {}
        for name, winner in winners.items():
            runs = [play(winner['A'], winner['T'], l) for l in assignments]
            sums = {k: sum(row[k] for row in runs) for k in runs[0]}
            require(sums['masked'] == (27*len(runs) if domain == 'mask' else 0), 'mask count')
            if domain == 'training':
                require(sums['net'] == winner['net'], 'training scalar check')
            table[name] = sums
            ledgers[name] = [r['net'] for r in runs]
        # The independent sampling unit here is a schedule with both polarities.
        for name, nets in ledgers.items():
            diffs = [sum(ledgers['full'][i:i+2]) - sum(nets[i:i+2])
                     for i in range(0, len(nets), 2)]
            table[name]['paired_full_win_tie_loss'] = [sum(d > 0 for d in diffs),
                                                       diffs.count(0), sum(d < 0 for d in diffs)]
        out[domain] = dict(lifetimes=len(assignments), phase_sizes=[sizes[i] for i in range(3)],
                           totals=table)
    return out


def evaluate():
    scores, winners = optimize()
    require(choice(winners) == json.loads((HERE/'selected.json').read_text()), 'choice drift')
    top = [list(divmod(c, 256)) for c, s in enumerate(scores) if s == max(scores)]
    return dict(winners=winners, optimal_codes=top, landscape=walk(scores), tests=transfer(winners)), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    result, scores = evaluate()
    artifacts = {'results.json': json.dumps(result, indent=2)+'\n',
                 'scores.csv': 'action,transition,net\n'+''.join(
                     f'{c//256},{c%256},{s}\n' for c, s in enumerate(scores))}
    for file, text in artifacts.items():
        p = HERE/file
        if args.record:
            with p.open('x') as out:
                out.write(text)
        require(p.read_text() == text, file)
    print(result['optimal_codes'], result['landscape'])
    for name, block in result['tests'].items():
        rows = block['totals']
        print(name, *(rows['full'][k] for k in ('ticks', 'correct', 'net')),
              rows['additive']['correct'], rows['additive']['net'],
              rows['additive']['paired_full_win_tie_loss'])


if __name__ == '__main__':
    main()
