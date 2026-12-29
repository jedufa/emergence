"""Matched diagnostic copies, never additional founder evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import subprocess
import time

from . import run as r

NAMES = 'sham lag3 reset6 latest zero displaced ordered permuted ordered_latest permuted_latest'.split()
COLS = ('trial hazards ticks active decisions births paid risk gathers bad good earned lost '
        'altered revisits returns relocated').split()


def read(parent, cohort):
    assigned = r.HERE/'reservations'/cohort/'assignments.csv'
    path = parent/'results.csv'
    review = r.review(assigned, path)
    r.require(review == json.loads((parent/'review.json').read_text()), 'parent review mismatch')
    with path.open() as src:
        rows = list(csv.DictReader(src))
    return rows, review


def transfer(exe, work, row):
    seed, arm, field = int(row['seed']), row['arm'], int(row['field'])
    dest = work/f'{seed}-{arm}'
    dest.mkdir()
    with (dest/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, dest, str(seed), str(field), str(r.ARMS.index(arm))],
                                      timeout=720, stderr=err)
    (dest/'output').write_bytes(raw)
    for name in ('prefix', 'entry', 'entry.prior', 'sham', 'sham.prior'):
        key = name.replace('sham', 'normal').replace('.', '_')+'_sha256'
        r.require(r.digest(dest/name) == row[key], 'parent or sham state drift '+name)
    rows = []
    hidden = arm in ('hidden', 'combined')
    for line, trial in zip(csv.reader(io.StringIO(raw.decode('ascii'))),
                           NAMES if hidden else NAMES[:5], strict=True):
        r.require(line[0] == trial, 'unexpected order')
        x = dict(zip(COLS[1:], map(int, line[1:]), strict=True))
        r.require(0 < x['ticks'] <= 14400 and (not x['active'] or x['ticks'] == 14400)
                  and x['bad']+x['good'] <= x['gathers'] <= x['decisions']
                  and x['returns'] <= x['revisits'] <= x['gathers']
                  and 0 <= x['risk'] <= x['decisions']
                  and ((0 <= x['hazards'] <= 1024) if hidden else x['hazards'] == -1), 'counters')
        if trial == 'sham':
            r.require(x['active'] == int(row['active']) and x['births'] == int(row['challenge_births'])
                      and x['ticks'] == int(row['challenge_ticks']) and not x['altered'], 'sham drift')
        rows.append(dict(seed=seed, arm=arm, field=field, trial=trial, **x,
                         sha256=r.digest(dest/trial), prior_sha256=r.digest(dest/(trial+'.prior'))))
    r.require(len({x['hazards'] for x in rows}) == 1, 'hazard budget')
    return rows


def follow(parent, work, cohort, mode, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    rows, review = read(parent, cohort)
    entries = [row for row in rows if int(row['entry_active'])]
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'refuges.cpp')
    fresh = r.build(work/'field', mode)
    r.emit(work/'receipt.json', dict(parent=review['results_sha256'], mode=mode, jobs=jobs,
           sources=r.digest(exe.with_suffix('.sources')), field_sources=r.digest(fresh.with_suffix('.sources')),
           driver=r.digest(Path(__file__))))
    # Field robustness for the nominated case and an unranked comparison.
    # Rotate within this panel, without consuming the withheld founders.
    pairs = {int(x['seed']): int(x['field']) for x in rows}
    keys = list(pairs)
    field_rows = []
    for case in review['followup']:
        s = case['seed']
        new = pairs[keys[(keys.index(s)+1) % len(keys)]]
        field_rows.append(r.simulate(fresh, work/'field'/str(s), s, 'combined', new))
    r.table(work/'alternate.csv', field_rows)
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, batch in enumerate(pool.map(lambda row: transfer(exe, work, row), entries), 1):
            results.extend(batch)
            if i % 4 == 0 or i == len(entries):
                print(i, '/', len(entries), round(time.monotonic()-start, 1), flush=True)
    if results:
        r.table(work/'challenges.csv', results)
    r.emit(work/'elapsed.json', dict(build_and_alternate=start-t0,
           transfers=time.monotonic()-start, entries=len(entries), branches=len(results),
           prefix_ticks=57600*len(entries), challenge_ticks=sum(x['ticks'] for x in results),
           alternate_ticks=sum(x['ticks'] for x in field_rows)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=6)
    args = cli.parse_args()
    follow(args.parent.resolve(), args.work.resolve(), args.cohort, args.mode, args.jobs)
