"""Audit the paired exception ledgers. All differences are exposed minus clean."""
import argparse
from itertools import product
import json
from pathlib import Path
from .generate import IDS, source
from .. import census
from ..noise import read as archive

CASES = ((0, 1), (1, 1))
CUTS = source.CUTS
check = census.check


def layout(folder, ids):
    names = sorted(p.name for p in folder.glob('*.txt'))
    width = 8 if len(names) == len(ids)//8 else 64
    check(names == [f'{i}.txt' for i in ids[::width]], 'missing or unexpected chunk')
    for start, name in zip(ids[::width], names, strict=True):
        with (folder/name).open(encoding='ascii') as f:
            for i in range(start, start+width):
                for cut in census.CUTS:
                    check(f.readline().startswith(f'{i} 1 1 {cut} '), 'warm order')
                for (noise, active), cut in product(CASES, CUTS):
                    check(f.readline().startswith(f'b {i} {noise} {active} {cut} '), 'branch order')
            check(not f.readline(), 'extra records')


def progress(series, keys):
    for x, y in zip(series, series[1:]):
        check(all(y[k] >= x[k] and (x['live'] or y[k] == x[k]) for k in keys),
              'counter regression or resurrection')
        dt = y['tick'] - x['tick']
        choices = y['choices'] - x['choices']
        check((not x['live'] or dt > 0) and dt <= choices <= 256*dt, 'elapsed decisions')
        check(0 <= y['bad']-x['bad'] <= y['takes']-x['takes'] <= choices, 'feeding increment')
        check(y['flips']-x['flips'] <= y['gaps']-x['gaps'] <= choices, 'pause increment')


def read(folder, ids=IDS):
    folder = Path(folder)
    layout(folder, ids)
    # Shared decoder checks coverage, handoff, rank, legal tables, census
    # membership, population balance and energy accounting at every cut.
    warm, branches, _ = archive.read(folder, ids, CASES, CUTS)
    out = {}
    for i in ids:
        history = [warm[i, cut] for cut in census.CUTS]
        progress(history, ['tick', *census.COUNTS])
        for noise, active in CASES:
            series = [branches[i, noise, active, cut] for cut in CUTS]
            progress(series, ['tick', *archive.FIELDS[9:-1]])
            for r in series:
                check(r['shocks'] <= r['gaps'], 'exception without a pause')
                check(r['replaced'] <= r['dropped'] <= 127*r['replaced'], 'displaced energy')
                check(r['excess'] <= 9*r['died'], 'death overshoot')
                check(r['born'] <= r['takes']-r['bad'], 'unfunded birth')
            net = r['finish']-r['initial']+r['dropped']-r['excess']
            out[i, noise] = dict(r, code=r['draw'] or '-', births=r['born'],
                                 net_energy=net, extinct=int(not r['live']))
    return out


def report(rows, ids=IDS):
    check(set(rows) == set(product(ids, (0, 1))), 'incomplete pairs')
    fields = ['extinct', 'live', 'births', 'died', 'replaced', 'initial', 'finish', 'net_energy',
              'choices', 'takes', 'bad', 'gaps', 'flips', 'shocks', 'edits', 'proposed',
              'dropped', 'excess', 'high']
    totals = {name: {k: sum(rows[i, n][k] for i in ids) for k in fields}
              for n, name in enumerate(('clean', 'exposed'))}
    paired = {}
    for k in fields:
        d = [rows[i, 1][k]-rows[i, 0][k] for i in ids]
        paired[k] = dict(higher=sum(v > 0 for v in d), lower=sum(v < 0 for v in d),
                         tied=d.count(0), difference=sum(d))
    return dict(assigned=len(ids), extinct_at_split=sum(not rows[i, 0]['start'] for i in ids),
                totals=totals, exposed_minus_clean=paired)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--repeat', action='store_true')
    from .generate import REPEAT
    args = cli.parse_args()
    ids = REPEAT if args.repeat else IDS
    print(json.dumps(report(read(args.folder, ids), ids), indent=2, sort_keys=True))
