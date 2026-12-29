"""Regenerate all confidence comparisons from public inputs and optional native observations."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..sampling.run import encode
from . import native as n, audit, ledger

check, e, HERE = n.check, n.e, n.HERE


def panels(reference, tables):
    person, costs = reference['person'], ledger.environment(reference)
    result = {}
    for trial in n.TRIALS:
        offers = n.schedule(*trial)
        for sign in (-1, 1):
            paths = {arm: ledger.play(person, costs, offers, sign, arm, tables) for arm in n.ARMS}
            check(paths['k2'] == paths['sham'], 'sham differs')
            check([{k:v for k, v in d.items() if k != 'event'} for d in paths['k1']] ==
                  [{k:v for k, v in d.items() if k != 'event'} for d in paths['collapse']],
                  'collapse differs from one-level physical rule')
            result[(*trial, sign)] = paths
    return result


def summarize(paths, noise, totals):
    case = dict(split=ledger.split(paths['k1'], paths['k2']))
    for arm, steps in paths.items():
        phases = [ledger.score(steps, i) for i in range(3)]
        for i, row in enumerate(phases, 1):
            totals.setdefault((noise, arm, i), Counter()).update(row)
        values = {k:sum(r[k] for r in phases) for k in ('net', 'latent', 'live', 'realized')}
        for span in ('first5', 'last5'):
            values[span] = sum(r[span] for r in phases[1:])
        values['survival'] = phases[-1]['survived']
        case[arm] = values
    return case


def compare(cases, noise, body, tape, arm):
    group = [r for (name, b, j, _), r in cases.items()
             if name == noise and (not body or b == body) and (tape == -1 or j == tape)]
    row = dict(noise=noise, body=body, tape=tape, arm=arm, pairs=len(group))
    for k in group[0]['k2']:
        deltas = [r['k2'][k]-r[arm][k] for r in group]
        row[k] = sum(deltas)
        if k in ('net', 'latent'):
            row[k+'_wins'] = sum(d > 0 for d in deltas)
            row[k+'_ties'] = deltas.count(0)
            row[k+'_losses'] = sum(d < 0 for d in deltas)
    return row


def artifacts(meta, inputs=None):
    tables = n.selection()
    archives, _ = n.base.anchors()
    check(meta == n.driver.receipt(archives, meta['sources'], meta['transcript_sha256'], n.PANEL),
          'observation receipt')
    references = (n.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()
    cases, totals = {}, {}
    for i, original in enumerate(map(json.loads, references)):
        paths = panels(original, tables)
        if inputs is not None:
            archive, raw = inputs[i]
            check(archive == archives[i], 'archive order')
            audit.inspect(archive, raw, original, paths)
        for (noise, index, sign), group in paths.items():
            cases[noise, i+1, index, sign] = summarize(group, noise, totals)
    check(len(cases) == 128, 'missing body or regime')
    rows = [dict(noise=name, arm=arm, phase=i, **scores)
            for (name, arm, i), scores in totals.items()]
    grouped = [(body, -1) for body in range(5)]+[(0, j) for j in range(8)]
    pairs = [compare(cases, name, body, tape, arm) for name in n.NOISE
             for body, tape in grouped for arm in n.ARMS if arm != 'k2']
    margins = [r['net'] for r in pairs if r['arm'] == 'k1' and not r['body'] and r['tape'] == -1]
    predictions = dict(independent_positive=margins[0] > 0, burst_smaller=margins[1] < margins[0])
    splits = {name:Counter(v['split'] for key, v in cases.items() if key[0] == name)
              for name in n.NOISE}
    masks = {name:[sum(flip for _, flip, _ in n.schedule(name, j)) for j in range(8)]
             for name in n.NOISE}
    outputs = {'totals.csv':encode(rows), 'pairs.csv':encode(pairs)}
    summary = dict(native=meta, predictions=predictions, flips_by_tape=masks, first_split=splits,
                   sha256={k:e.digest(v) for k, v in outputs.items()})
    outputs['results.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    return outputs


def evaluate(work):
    return artifacts(*n.driver.read(work, n.PANEL))


def verify(work=None):
    outputs = (evaluate(work) if work is not None else
               artifacts(json.loads((HERE/'results.json').read_bytes())['native']))
    for name, body in outputs.items():
        check((HERE/name).read_bytes() == body, 'noisy evidence drift '+name)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, help='private two-build observations')
    args = cli.parse_args()
    verify(args.work)
    print('All noisy panel calculations verified.')
