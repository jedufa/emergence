"""Split patch arrangement from temporal persistence on reused combined seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import time

from . import run as r
from .follow import read

LAYOUTS = ('fixed', 'scattered', 'rotating', 'rotating_scattered')
COLS = ('hazards_low hazards_high at2400 at4800 entry_active active ticks decisions births '
        'risk gathers earned lost paid challenge_ticks challenge_births challenge_decisions '
        'challenge_risk').split()
FRAMES = r.STATES[:5]


def evaluate(exe, work, task):
    root, layout = task
    out = work/(root['seed']+'-'+layout)
    out.mkdir()
    with (out/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, out, root['seed'], root['field'], str(LAYOUTS.index(layout))],
                                      timeout=480, stderr=err)
    (out/'output').write_bytes(raw)
    hashes = {name.replace('.', '_')+'_sha256': r.digest(out/name) for name in FRAMES}
    return dict(seed=root['seed'], field=root['field'], layout=layout,
                **dict(zip(COLS, map(int, raw.split()), strict=True)), **hashes)


def summarize(parent, folder):
    roots = {x['seed']: x for x in parent if x['arm'] == 'combined'}
    groups = {k: {} for k in LAYOUTS}
    with (folder/'structure.csv').open() as f:
        rows = list(csv.DictReader(f, strict=True))
    r.require([(x['seed'], x['layout']) for x in rows] ==
              [(s, k) for s in roots for k in LAYOUTS], 'coverage')
    for raw in rows:
        seed, key = raw['seed'], raw['layout']
        root = roots[seed]
        r.require(raw['field'] == root['field'] and None not in raw and None not in raw.values(),
                  'assignment')
        x = {k: int(raw[k]) for k in COLS}
        groups[key][seed] = x
        ref = groups['fixed'][seed]
        for k in ['hazards_low', 'hazards_high']:
            r.require(x[k] == ref[k] and x[k]%4 == 0, 'quality totals')
        r.require(min(x.values()) >= 0 and x['hazards_low'] <= x['hazards_high'] <= 1024
                  and max(x[k] for k in COLS[2:6]) <= 512 and 1 <= x['ticks'] <= 72000
                  and (not x['active'] or x['ticks'] == 72000)
                  and all(not x[k] or x[old] for k, old in zip(COLS[3:6], COLS[2:5]))
                  and x['challenge_ticks'] == max(0, x['ticks']-57600)
                  and bool(x['challenge_ticks']) == bool(x['entry_active'])
                  and x['challenge_risk'] <= x['challenge_decisions'] <= 512*x['challenge_ticks']
                  and x['challenge_risk'] <= x['risk'] <= x['decisions']
                  and x['ticks'] <= x['decisions'] <= 512*x['ticks']
                  and x['challenge_births'] <= x['births'] <= x['decisions']//2
                  and x['gathers'] <= x['decisions'] and x['earned']+x['lost'] <= 7*x['gathers'],
                  'accounting')
        if key == 'fixed':
            common = [*COLS[2:-2], *(name.replace('.', '_')+'_sha256' for name in FRAMES)]
            r.require(all(raw[k] == root[k] for k in common), 'unchanged replay')
    result = {}
    for key, group in groups.items():
        events = {}
        for k in COLS[2:6]:
            trial = {s for s in roots if group[s][k]}
            base = {s for s in roots if groups['fixed'][s][k]}
            events[k] = dict(occupied=len(trial), wins=len(trial-base), losses=len(base-trial))
        result[key] = dict(assigned=len(group), events=events,
                           ticks=sum(x['ticks'] for x in group.values()),
                           decisions=sum(x['decisions'] for x in group.values()),
                           births=sum(x['births'] for x in group.values()),
                           median_risk=median(x['risk']/x['decisions'] for x in group.values()),
                           median_ticks=median(x['ticks'] for x in group.values()))
    return result


def audit(parent, cohort, folder):
    rows, review = read(parent, cohort)
    spec = json.loads((folder/'receipt.json').read_text())
    r.require(spec['parent'] == review['results_sha256'] and
              spec['design'] == r.digest(r.HERE/'STRUCTURE.md') and
              spec['results'] == r.digest(folder/'structure.csv'), 'structure provenance')
    return summarize(rows, folder)


def run(parent, work, cohort, mode, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    rows, review = read(parent, cohort)
    tasks = [(x, k) for x in rows if x['arm']=='combined' for k in LAYOUTS]
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'structure.cpp')
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, x in enumerate(pool.map(lambda task: evaluate(exe, work, task), tasks), 1):
            results.append(x)
            if i%16 == 0:
                print(i, '/', len(tasks), round(time.monotonic()-start, 1), flush=True)
    r.table(work/'structure.csv', results)
    r.emit(work/'receipt.json', dict(parent=review['results_sha256'], mode=mode, jobs=jobs,
           driver=r.digest(Path(__file__)), sources=r.digest(exe.with_suffix('.sources')),
           design=r.digest(r.HERE/'STRUCTURE.md'), binary=r.digest(exe),
           build_seconds=start-t0, elapsed=time.monotonic()-start, results=r.digest(work/'structure.csv')))
    r.emit(work/'audit.json', audit(parent, cohort, work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=(*r.COHORTS, 'replication'))
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=5)
    a = cli.parse_args()
    run(a.parent.resolve(), a.work.resolve(), a.cohort, a.mode, a.jobs)
