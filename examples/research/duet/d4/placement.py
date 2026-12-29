"""Repeat the first two blocks with four phases of the same combined quality map."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import subprocess
import time

from . import run as r
from .follow import read

COUNTS = 'ticks active births decisions good bad risk'.split()
COLS = ['seed', 'field', 'dx', 'dy', *[k+str(b) for b in (1, 2) for k in COUNTS], 'first_birth']


def run(pilot, discovery, work, mode, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external location required')
    parent = [x for path, group in zip((pilot, discovery), r.COHORTS, strict=True)
              for x in read(path, group)[0] if x['arm'] == 'combined']
    start = time.monotonic()
    exe = r.build(work, mode, 'placement.cpp')
    baseline = r.build(work/'census', mode, 'alignment.cpp')
    keys = ''.join(f"{x['seed']} {x['field']}\n" for x in parent).encode()
    data = subprocess.check_output([baseline], input=keys)
    (work/'alignment.csv').write_bytes(data)
    placements = list(csv.DictReader(io.StringIO(data.decode())))
    r.require(len(placements) == 4*len(parent) == 320, 'placement coverage')

    def test(x):
        dest = work/x['seed']
        dest.mkdir()
        raw = subprocess.check_output([exe, dest, x['seed'], x['field']], text=True, timeout=160)
        rows = list(csv.DictReader(io.StringIO(raw), fieldnames=COLS))
        r.require(len(rows) == 4 and r.digest(dest/'0') == x['prefix_sha256']
                  and rows[0]['active1'] == x['at2400'] and rows[0]['active2'] == x['at4800'],
                  'opening reproduction')
        return [dict(row, prefix_sha256=r.digest(dest/str(i))) for i, row in enumerate(rows)]

    with ThreadPoolExecutor(jobs) as pool:
        result = [row for group in pool.map(test, parent) for row in group]
    for x, y in zip(placements, result, strict=True):
        r.require(all(x[k] == y[k] for k in COLS[:4]), 'assignment mismatch')
    r.table(work/'openings.csv', result)
    r.emit(work/'receipt.json', dict(seconds=time.monotonic()-start, mode=mode, jobs=jobs,
           sources=r.digest(exe.with_suffix('.sources')), alignment=r.digest(baseline.with_suffix('.sources'))))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('pilot', 'discovery', 'work'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=4)
    a = cli.parse_args()
    run(a.pilot, a.discovery, a.work.resolve(), a.mode, a.jobs)
