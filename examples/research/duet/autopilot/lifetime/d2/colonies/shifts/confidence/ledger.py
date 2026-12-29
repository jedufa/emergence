"""Audit the matched starting populations and all signed-offer counters."""
from itertools import product
from pathlib import Path
from .generate import IDS
from .. import census
from ..noise import read as archive

CASES = ((0, 1), (1, 1), (2, 1))
CUTS = archive.CUTS
check = census.check


def layout(folder, ids, cases=CASES, cuts=CUTS):
    names = sorted(p.name for p in folder.glob('*.txt'))
    width = 8 if len(names) == len(ids)//8 else 32
    check(names == [f'{i}.txt' for i in ids[::width]], 'missing or unexpected chunk')
    for start, name in zip(ids[::width], names, strict=True):
        with (folder/name).open(encoding='ascii') as f:
            for i in range(start, start+width):
                for cut in census.CUTS:
                    check(f.readline().startswith(f'{i} 1 1 {cut} '), 'warm order')
                for (noise, active), cut in product(cases, cuts):
                    check(f.readline().startswith(f'b {i} {noise} {active} {cut} '), 'branch order')
            check(not f.readline(), 'extra records')


def progress(series, keys, signed=False):
    for x, y in zip(series, series[1:]):
        check(all(y[k] >= x[k] and (x['live'] or y[k] == x[k]) for k in keys),
              'counter regression or resurrection')
        dt = y['tick'] - x['tick']
        choices = y['choices'] - x['choices']
        check((not x['live'] or dt > 0) and dt <= choices <= 256*dt, 'elapsed decisions')
        check(0 <= y['bad']-x['bad'] <= y['takes']-x['takes'] <= choices, 'feeding increment')
        gaps = y['gaps']-x['gaps']
        check(gaps <= choices and y['flips']-x['flips'] <= (choices-gaps if signed else gaps),
              'offer increment')
        if signed:
            check(y['shocks']-x['shocks'] <= choices-gaps, 'inversion increment')


def read(folder, ids=IDS, *, rich=False, reliable=False, four=False):
    folder = Path(folder)
    cases, cuts = (CASES[:2], CUTS[:3]) if rich else (CASES, CUTS)
    if four:
        check(rich and not reliable, "four state design")
        cases = ((1, 0),)
    if reliable:
        check(rich, "reliable requires rich payment")
        cases = ((2, 1),)
    layout(folder, ids, cases, cuts)
    # Shared decoder checks coverage, handoff, rank, legal tables, census
    # membership, population balance and energy accounting at every cut.
    warm, branches, _ = archive.read(folder, ids, cases, cuts, signed_switches=True,
                                     gain=9 if rich else 6)
    out = {}
    for i in ids:
        history = [warm[i, cut] for cut in census.CUTS]
        progress(history, ['tick', *census.COUNTS])
        for noise, active in cases:
            series = [branches[i, noise, active, cut] for cut in cuts]
            progress(series, ['tick', *archive.FIELDS[9:-1]], signed=True)
            for r in series:
                check(noise == 1 or not r['shocks'], 'inversion in clean arm')
                check(r['replaced'] <= r['dropped'] <= 127*r['replaced'], 'displaced energy')
                check(r['excess'] <= 9*r['died'], 'death overshoot')
                check(r['born'] <= r['takes']-r['bad'], 'unfunded birth')
            net = r['finish']-r['initial']+r['dropped']-r['excess']
            out[i, noise] = dict(r, code=r['draw'] or '-', births=r['born'],
                                 net_energy=net, extinct=int(not r['live']))
    return out
