"""Predict every changed hidden value directly from a single perturbation."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import mechanism as m, run as own

r, check, HERE = m.r, m.check, m.HERE


def alternating(h):
    return 1-2*(h % 2)


def linear(h, s):
    """Impulse at lag h on all six rows, ignoring the fifth row's hard limits."""
    check(h >= 0, 'negative lag')
    first = s if h == 0 else 0
    second = s*alternating(h) if h < 2 else 0
    third = (s, -2*s, s)[h] if h < 3 else 0
    fourth = 0 if h < 2 else (s if h == 2 else 2*s*alternating(h))
    fifth = (2*h-1)*s*alternating(h) if h else 0
    return first, second, third, fourth, fifth, second


def bounded(value):
    return max(-1023, min(1023, value))


def normalize(trace):
    """Compute factual states from differences and an alternating prefix sum."""
    balances = [0]*3
    running = fifth = fourth = 0
    values = [0]
    for t, step in enumerate(trace[:-1], 1):
        a, b, c = balances[-3:]
        e = step.energy
        running += alternating(t)*(b-a)
        raw = -(c-2*b+a)-fourth-fifth
        values.append(raw)
        fourth, fifth = alternating(t)*running, bounded(raw)
        state = (e, e-c, e-2*c+b, fourth, fifth, e-c)
        check(state == trace[t].state and max(map(abs, state[:4])) < 1023,
              'factual difference equations or saturation assumption')
        balances.append(e)
    return values


def delta(factual, unclipped, lag, size, error):
    """Only clipping corrections from earlier ticks need to be propagated."""
    change = linear(lag, size)
    state = [x+y for x, y in zip(factual, change, strict=True)]
    check(max(map(abs, state[:4])) < 1023, 'upstream clipping')
    naive = state[4]
    state[4] = bounded(unclipped+change[4]-error)
    return tuple(state), state[4]-naive, naive


def probe(trace, rows, model, base, edit, size):
    start = edit+1
    state = trace[edit].state
    error = 0
    for t in range(start, len(trace)):
        step = trace[t]
        lag = t-start
        state = r.update(rows, state, trace[t-1].energy+(size if not lag else 0))
        prediction, error, naive = delta(step.state, base[t], lag, size, error)
        check(prediction == state, 'incorrect impulse response')
        scores, action, strict = r.score(rows, state, step.base)
        check(tuple(scores) == m.n.decisions.dense_scores(model, prediction, step.base),
              'score disagreement')
        yield t+1, action != step.action, naive, state[4], step.state[4], error
        if action != step.action:
            return


def compute(work, folder):
    group, lives, _ = m.n.read(work, folder)
    totals, confusion, unit, delays, stale = Counter(), Counter(), [], [], []
    for uid, trace in sorted(lives.items()):
        pair = group.pairs[uid]
        rows = r.decode(pair)
        model = r.source.model(pair)
        base = normalize(trace)
        totals['factual_updates'] += len(base)-1
        for mode in own.MODES:
            for i, v in own.propose(trace, mode):
                s = v-trace[i].energy
                totals['probes'] += 1
                totals['unchanged'] += not s
                for choice, changed, naive, real, factual, err in probe(trace, rows, model, base, i, s):
                    totals['checked_states'] += 1
                    totals['different_from_linear'] += err != 0
                    totals['different_sign'] += r.sign(real) != r.sign(naive)
                    delay = choice-i-2
                    if uid == m.SUBJECT and mode != 'stale' and choice == m.TARGET:
                        flip = lambda x: int(r.sign(x) != r.sign(factual))
                        confusion[str(flip(naive))+'_'+str(flip(real))] += 1
                        if changed and delay >= 6:
                            unit.append(dict(edit=i+1, size=s, naive=naive, actual=real))
                    if changed:
                        totals[mode+'_hits'] += 1
                        if delay >= 6:
                            delays.append(choice)
                            if mode == 'stale':
                                stale.append(dict(actor=uid, choice=choice, edit=i+1, size=s, delay=delay,
                                                  factual=factual, predicted_linear=naive, actual=real))
    detail = json.loads((HERE/'mechanism.json').read_bytes())['first_positions']
    check(len(unit) == 58 and {(x['edit'], x['size']) for x in unit} ==
          {(x['index'], x['edit']) for x in detail}, 'changed cases')
    check((totals['factual_updates'], totals['stale_hits'], totals['plus_hits'],
           totals['minus_hits']) == (1284, 321, 836, 885), 'replication')
    return dict(totals=totals, unit=sorted(unit, key=lambda x:x['edit']),
                wrong_magnitude=sum(abs(x['naive']) != abs(x['actual']) for x in unit),
                wrong_sign=sum(r.sign(x['naive']) != r.sign(x['actual']) for x in unit),
                stale=stale, confusion=confusion, delayed_hits=len(delays),
                plan_sha256=m.n.digest((HERE/'COUNTER.md').read_bytes()),
                mechanism_sha256=m.n.digest((HERE/'mechanism.json').read_bytes()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    file = HERE/'counter.json'
    result = compute(args.work, args.observations)
    raw = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with file.open('xb') as f:
            f.write(raw)
    check(raw == file.read_bytes(), 'different counter result')
    print(result['totals'], result['confusion'], result['wrong_magnitude'], result['wrong_sign'])
