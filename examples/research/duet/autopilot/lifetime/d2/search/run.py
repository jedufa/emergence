"""Compare the blind restarts and validate selected strands independently."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from ...association import protocol as p
from ...retention import run as reader
from ..represent.circuit import Circuit

HERE = Path(__file__).resolve().parent
METHODS = ('redraw', 'sign', 'oriented')
ZERO = (0,) * 7
check = reader.check


def parse(raw):
    lines = raw.splitlines()
    check(len(lines) == 384, 'restart count')
    for index, line in enumerate(lines):
        family, seed, method, cost, motor, digits, rank = line.split()
        f, s, m = map(int, (family, seed, method))
        k, w = int(cost), int(motor)
        check((f, s, m) == (index//192, (index//3)%64, index%3), 'order')
        check(1 <= k <= 32768 and -1 <= w < 7**6 and (w != -1 or k == 32768), 'budget')
        check(len(digits) == 27 and set(digits) <= set('012') and int(rank) >= 0, 'encoding')
        yield ('level', 'order')[f], s, METHODS[m], k, w, digits


def circuit(digits, w, diagonal=True):
    links = iter(int(c)-1 for c in digits)
    rows = []
    for i in range(6):
        row = tuple(next(links) for j in range(i+2))
        rows.append(row if diagonal else (*row[:-1], 0))
    return Circuit(tuple(rows), tuple((w // 7**i) % 7 - 3 for i in range(6)))


def play(net, family, gap, cue=24, delta=36, noise=None, reset=False, dense=False):
    a, b = 48-cue, 48+cue
    cues = ((a,a),(b,b)) if family == 'level' else ((a,b),(b,a))
    states, correct, margins = [], 0, []
    if dense:
        pair = tuple('s'+''.join(str(v+3) for v in strand) for strand in net.strands())
    for first, low, query in p.QUESTIONS:
        history = list(p.history(cues, first, low, gap))
        history[2], history[6] = ((48+delta, 48-delta) if not low else (48-delta, 48+delta))
        if noise is not None:
            i, x = noise
            check(0 <= i < gap, 'noise outside gap')
            history[7+i] = x
        values = (() if reset else tuple(history)) + cues[query]
        state = (0,) * 6
        for x in values:
            state = net.step(state, x)
        vote = net.signed(state)
        target = p.target(first, low, query)
        if dense:
            hidden, scores = reader.direct(pair, values, 0, ZERO)
            check(tuple(hidden) == state and list(scores) == [-96*vote,0,0,0,0,96*vote,0],
                  'strand disagreement')
        states.append(tuple((x > 0) - (x < 0) for x in state))
        margins.append(vote if target else -vote)
        correct += margins[-1] > 0
    return correct, states, min(margins)


def probe(family, seed, method, cost, w, digits):
    net = circuit(digits, w)
    train = [play(net, family, gap, dense=True) for gap in p.GAPS]
    check(all(k == 8 for k, _, _ in train), 'non-strict winner')
    states = [h for _, rows, _ in train for h in rows]
    gaps = [g for g in range(41) if play(net, family, g)[0] == 8]
    amps = {}
    for arg in ({'cue': 25}, {'cue': 18}, {'delta': 35}, {'delta': 30}):
        key, x = next(iter(arg.items()))
        amps[key + str(x)] = [play(net, family, g, **arg)[0] for g in p.GAPS]
    reset = [play(net, family, g, reset=True)[0] for g in p.GAPS]
    ablated = circuit(digits, w, False)
    removed = [play(ablated, family, g)[0] for g in p.GAPS]
    check(max(reset+removed) <= 4, 'negative control')
    # One changed position at a time. The other gap is unaltered and passes.
    stable = [[g,i,x] for g in p.GAPS for i in range(g) for x in (36,60)
              if play(net, family, g, noise=(i,x))[0] == 8]
    return dict(seed=seed, method=method, cost=cost, links=digits, motor=w, votes=net.vote,
                states=''.join(''.join('-0+'[x+1] for x in h) for h in states),
                minimum_vote=min(t[2] for t in train), gaps=gaps, amplitudes=amps,
                reset=reset, no_diagonal=removed, stable=stable)


def summarize(winners):
    return dict(passes=len(winners), designs=len({(r['links'], r['motor']) for r in winners}),
                patterns=len({r['states'] for r in winners}),
                amplitudes={k: sum(r['amplitudes'][k] == [8,8] for r in winners)
                            for k in ('cue25','cue18','delta35','delta30')},
                maximum_stable=max((len(r['stable']) for r in winners), default=None),
                all_stable=sum(len(r['stable']) == 26 for r in winners),
                gap_frequency=[sum(g in r['gaps'] for r in winners) for g in range(41)])


def recount(raw):
    trials = list(parse(raw))
    result = {}
    for family in p.CUES:
        selected = [row for row in trials if row[0] == family]
        winners = [probe(*row) for row in selected if row[4] >= 0]
        rows = {}
        for name in METHODS:
            rows[name] = dict(presentations=sum(k for _,_,m,k,_,_ in selected if m == name),
                              **summarize([r for r in winners if r['method'] == name]))
        result[family] = dict(by_method=rows, overall=summarize(winners), winners=winners)
    return result


def repeat():
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d)/'select'
        subprocess.run(['g++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-Werror',
                        HERE/'solver.cpp', '-o', exe], check=True)
        return subprocess.check_output([exe, '0', '64', '32768'], text=True).replace(' ', '\t')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', action='store_true')
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    raw = (HERE/'trials.tsv').read_text()
    if args.repeat:
        check(raw == repeat(), 'solver drift')
    result = recount(raw)
    text = json.dumps(result, indent=2)+'\n'
    path = HERE/'results.json'
    if args.record:
        with path.open('x') as out:
            out.write(text)
    check(path.read_text() == text, 'result drift')
    for family, block in result.items():
        print(family, block['overall'])
        for name, row in block['by_method'].items():
            print(name, row['passes'], row['presentations'], row['amplitudes'])


if __name__ == '__main__':
    main()
