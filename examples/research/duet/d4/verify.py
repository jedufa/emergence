"""Check historical byte identity, physical ledgers and exact CPU continuation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess

from . import run as r


def checked(exe, folder, seed, arm, field, period):
    first = folder/'original'
    row = r.simulate(exe, first, seed, arm, field, period)
    if arm == 'baseline':
        path = r.HERE.parent/'experience/duplication/recurrence/data/panel.csv'
        with path.open() as src:
            ref, = (x for x in csv.DictReader(src) if int(x['seed']) == seed)
        for k in ('prefix', 'entry', 'entry_prior', 'normal', 'normal_prior'):
            r.require(row[k+'_sha256'] == ref[k+'_sha256'], 'historical '+k)
        for k in ('ticks', 'decisions', 'births', 'paid'):
            r.require(row[k] == int(ref[k])+int(ref['normal_'+k]), 'historical '+k)
        r.require(row['active'] == int(ref['normal_active']), 'historical occupancy')
    for stage, name in r.CHECKPOINTS.items():
        if not (first/name).exists():
            continue
        r.simulate(exe, folder/f'from{stage}', seed, arm, field, period, parent=first, stage=stage)
        key = r.identity(exe)
        for invalid in [(seed+1, key), (seed, (key[0], bytes(32)))]:
            try:
                r.restore(first, invalid[0], stage, invalid[1])
            except ValueError:
                continue
            raise ValueError('incompatible checkpoint accepted')
        invalid = folder/f'damaged{stage}'
        invalid.mkdir()
        image = bytearray((first/(name+'.sealed')).read_bytes())
        image[-33] ^= 1
        (invalid/(name+'.sealed')).write_bytes(image)
        try:
            r.restore(invalid, seed, stage, key)
        except ValueError:
            continue
        raise ValueError('corrupt checkpoint accepted')
    return dict(period=period, **row)


def verify(work, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external directory required')
    work.mkdir(parents=True)
    # Archived extinction and complete survival. The third is a D4 pilot
    # founder reused only for a season-spanning engineering check.
    cases = [(2936001787, 'baseline', 0, 0), (2937091394, 'baseline', 0, 0),
             (1130130379, 'combined', 1315040715, 8192)]
    def test(mode):
        root = work/mode
        exe = r.build(root, mode)
        physics = r.build(root/'physics', mode, 'checks.cpp')
        print(mode, subprocess.check_output([physics], text=True).strip(), flush=True)
        return [checked(exe, root/str(seed), seed, *args) for seed, *args in cases]

    with ThreadPoolExecutor(jobs) as pool:
        a, b = list(pool.map(test, ('main', 'alt')))
    r.require(a == b, 'native builds differ')
    r.require(a[1]['state3_sha256'] and a[2]['state1_sha256'], 'missing living recovery case')
    r.table(work/'verification.csv', a)
    print('Archived frames and totals, compatible saves, negative controls and both builds matched.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('--jobs', choices=(1, 2), type=int, default=2)
    args = cli.parse_args()
    verify(args.work.resolve(), args.jobs)
