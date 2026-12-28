"""Independent single-reading counterfactuals for the five matched stock choices."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from . import run as study
from ..reversal import native as actor

e, check = study.e, study.check


def contrast(bases, left, right, state_left, state_right):
    a, b = tuple(map(e.sign, state_left)), tuple(map(e.sign, state_right))
    c = Counter(values=int(state_left != state_right), signs=int(a != b), scores=int(left != right),
                relative=int(any(x-y != left[0]-right[0] for x, y in zip(left, right, strict=True))))
    witnesses = []
    for stock, base in bases.items():
        low = [x+y for x, y in zip(base, left, strict=True)]
        high = [x+y for x, y in zip(base, right, strict=True)]
        lo, hi = actor.winner(low), actor.winner(high)
        c.update(pairs=1, flips=int(lo != hi), binary=int({lo, hi} == {0, 5}),
                 ties=int(low.count(max(low)) > 1 or high.count(max(high)) > 1))
        if lo != hi:
            witnesses.append(dict(stock=stock, low=low, high=high, low_action=lo, high_action=hi))
    c.update(changed=int(c['flips'] > 0), task_changed=int(c['binary'] > 0))
    return dict(c), witnesses


def individual(archive, record):
    cap, p = archive['capture'], record['person']
    model = actor.Model(cap)
    _, width, prefix, readings, _, _ = actor.p.decode(cap)
    history = readings + p['bridge']
    check(len(readings) == 7 and len(history) == 11 and p['uid'] == model.uid, 'window')
    # Only the private score offsets go through the native replay.
    # Add each physical context separately after the last received input.
    model.base = [0]*7
    model.lookup.clear()
    segments = []

    def advance(inputs, off=False):
        a = actor.Actor(model, off, segments, tuple(prefix))
        for x in inputs:
            a.receive(x)
        return a.state, a.scores()

    hidden, memory = advance(history)
    check(segments[0][2][6][1:1+width] == model.initial and list(hidden) == p['hidden']
          and list(memory) == study.memory(archive, p), 'historical checkpoint')
    bases = {}
    for stock in study.n.STOCKS:
        d = record['first'][stock]
        features = d['features'].copy()
        features[1] = e.clip(p['energy']//8-16)
        base = bases[stock] = study.dot(p['policy'], features, [0]*7)
        check([x+y for x, y in zip(base, memory, strict=True)] == d['scores'], 'factual score')
    rows, examples = [], []

    def log(kind, loop, lag, low, high, x, y):
        stats, witnesses = contrast(bases, x[1], y[1], x[0], y[0])
        key = dict(seed=record['seed'], uid=p['uid'], width=width, kind=kind, loop=loop,
                   lag=lag, low=low, high=high)
        rows.append(dict(**key, **stats))
        if witnesses:
            examples.append(dict(**key, history=history, left=x[0], right=y[0], choices=witnesses))

    log('silence', 'native', 0, '', '', ((0,)*width, (0,)*7), (hidden, memory))
    for lag in range(1, 12):
        value = history[-lag]
        for kind, low, high in (('wide', 16, 128), ('local', max(1, value-1), value+1)):
            for off in (False, True):
                pair = []
                for x in (low, high):
                    inputs = history.copy()
                    inputs[-lag] = x
                    pair.append(advance(inputs, off))
                if off and lag > width:
                    check(pair[0] == pair[1], 'acyclic path exceeded width')
                log(kind, 'disabled' if off else 'native', lag, low, high, *pair)
    return rows, examples, actor.encode(model, segments)


def report(folder):
    records = [json.loads(r) for r in (folder/'entries.jsonl').read_bytes().splitlines()]
    rows, examples, inputs, outputs = [], [], [], []
    for record, archive in zip(records, study.n.assignments()[1], strict=True):
        check(archive['seed'] == record['seed'], 'origin order')
        if not record['person']:
            continue
        data, cases, (x, y) = individual(archive, record)
        rows.extend(data)
        examples.extend(cases)
        inputs.append(x)
        outputs.append(y)
    groups = {}
    for row in rows:
        key = row['kind'], row['loop'], row['lag']
        totals = groups.setdefault(key, Counter())
        totals.update(individuals=1, beyond=int(row['lag'] > row['width'] and row['changed']))
        totals.update({k: row[k] for k in ('values', 'signs', 'scores', 'relative', 'pairs',
                                          'flips', 'binary', 'ties', 'changed', 'task_changed')})
    summary = [dict(kind=kind, loop=loop, lag=lag, **counts)
               for (kind, loop, lag), counts in groups.items()]
    raw, expected = b''.join(inputs), b''.join(outputs)
    meta = dict(protocol='duet.needs.history.v1', entrants=len(inputs), updates=expected.count(b'\n'),
                inputs_sha256=e.digest(raw), outputs_sha256=e.digest(expected))
    return {'lags.csv': study.table(summary), 'effects.csv': study.table(rows),
            'examples.jsonl': b''.join(map(e.emit, examples)), 'history.json': e.emit(meta)}, raw, expected


def verify(folder=study.DATA, replay=False, record=False):
    study.verify(folder)
    artifacts, raw, expected = report(folder)
    if replay or record:
        with tempfile.TemporaryDirectory() as work:
            actor.verify(raw, expected, Path(work))
            for mode in actor.BUILDS:
                name = 'actor-'+mode+'.sources'
                check((Path(work)/name).read_bytes() == (actor.HERE/'data'/name).read_bytes(),
                      'native build drift')
    if record:
        for name, body in artifacts.items():
            e.late.save(folder/name, body)
    for name, body in artifacts.items():
        check((folder/name).read_bytes() == body, f'{name} drift')
    return json.loads(artifacts['history.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=study.DATA)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--record', action='store_true')
    args = cli.parse_args()
    print(verify(args.folder, args.replay, args.record))
