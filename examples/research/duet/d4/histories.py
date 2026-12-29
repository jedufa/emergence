"""Compare past exposure with transfer at fixed founder assignment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import subprocess
import time

from . import run as r
from .follow import read

HISTORIES = ('fixed', 'ordered', 'permuted')
TESTS = {-1: 'development', 0: 'return', 3: 'front', 4: 'remap'}
COLS = 'ticks active decisions births risk gathers earned lost paid'.split()


def one(exe, work, task):
    row, history = task
    seed = int(row['seed'])
    field = int(row['field'])
    if not int(row['at4800']):
        # Do not fake post-extinction observations or lost phases.
        return [dict(seed=seed, field=field, history=history, test='development', status='lost_before_fork',
                     **{k: row[k] for k in COLS}, sha256=row['entry_sha256'], prior=row['entry_prior_sha256'])]
    dest = work/f'{seed}-{history}'
    dest.mkdir()
    with (dest/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, dest, str(seed), str(field), str(HISTORIES.index(history))],
                                      timeout=600, stderr=err)
    (dest/'output').write_bytes(raw)
    for name in ('prefix', 'state1'):
        r.require(r.digest(dest/name) == row[name+'_sha256'], 'shared parent mismatch')
    out = []
    for line in csv.reader(io.StringIO(raw.decode('ascii'))):
        k = int(line[0])
        x = dict(zip(COLS, map(int, line[1:]), strict=True))
        horizon = 57600 if k == -1 else 14400
        r.require(0 < x['ticks'] <= horizon and (not x['active'] or x['ticks'] == horizon)
                  and 0 <= x['risk'] <= x['decisions'] and 0 <= x['gathers'] <= x['decisions'],
                  'trial ledger')
        name = 'entry' if k == -1 else str(k)
        sha, prior = [r.digest(dest/(name+s)) for s in ('', '.prior')]
        if history == 'fixed' and k in (-1, 0):
            old = 'entry' if k == -1 else 'normal'
            r.require((sha, prior) == (row[old+'_sha256'], row[old+'_prior_sha256']), 'reference drift')
        out.append(dict(seed=seed, field=field, history=history, test=TESTS[k], status='observed',
                        **x, sha256=sha, prior=prior))
    r.require([x['test'] for x in out] == (list(TESTS.values()) if out[0]['active'] else ['development']),
              'challenge coverage')
    return out


def run(parent, work, cohort, mode, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    rows, review = read(parent, cohort)
    tasks = [(x, h) for x in rows if x['arm'] == 'combined' for h in HISTORIES]
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'histories.cpp')
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, batch in enumerate(pool.map(lambda task: one(exe, work, task), tasks), 1):
            results.extend(batch)
            if i % 12 == 0:
                print(i, '/', len(tasks), round(time.monotonic()-start, 1), flush=True)
    r.table(work/'histories.csv', results)
    performed = [x for x in results if x['status'] == 'observed']
    r.emit(work/'receipt.json', dict(parent=review['results_sha256'], mode=mode, jobs=jobs,
           driver=r.digest(Path(__file__)), sources=r.digest(exe.with_suffix('.sources')),
           design=r.digest(r.HERE/'HISTORIES.md'), binary=r.digest(exe),
           build_seconds=start-t0, elapsed=time.monotonic()-start,
           physical_ticks=sum(x['ticks'] for x in performed),
           decisions=sum(x['decisions'] for x in performed)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=5)
    a = cli.parse_args()
    run(a.parent, a.work.resolve(), a.cohort, a.mode, a.jobs)
