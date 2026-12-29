"""Fixed-state consequences. Exact intact controls from both map positions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from . import audit, feedback, run as r

KEYS = ('shift positive boundary ticks active sampled observations scored different gather_more '
        'gather_less gather_rest gather_rest_good gather_rest_bad benefit cost').split()


def one(exe, work, root):
    dest = work/root['seed']
    dest.mkdir()
    with (dest/'errors').open('xb') as err:
        raw = subprocess.check_output([exe,dest,root['seed'],root['field'],'3'], stderr=err, timeout=600)
    (dest/'output').write_bytes(raw)
    for name in ('prefix','entry','entry.prior'):
        r.require(r.digest(dest/name)==root[name.replace('.', '_')+'_sha256'], 'parent frame')
    rows = []
    for line in raw.splitlines():
        counts = dict(zip(KEYS,map(int,line.split()),strict=True))
        path = dest/str(counts['shift'])
        rows.append(dict(seed=root['seed'], field=root['field'], **counts,
                         sha256=r.digest(path), prior=r.digest(path.with_suffix('.prior'))))
    return rows


def check(parent, cohort, folder):
    ref = parent/'feedback'
    feedback.check(parent, cohort, ref)
    spec = json.loads((folder/'receipt.json').read_text())
    r.require(spec['parent']==r.digest(ref/'feedback.csv') and spec['results']==r.digest(folder/'meals.csv'),
              'probe provenance')
    controls = [x for x in audit.rows(ref/'feedback.csv') if x['trial']=='replay']
    records = audit.rows(folder/'meals.csv')
    expected = [(x,p,b) for x in controls for p in (0,1) for b in (0,1)]
    for (x,p,b), y in zip(expected,records,strict=True):
        r.require(all(x[k]==y[k] for k in ('seed','field','shift','ticks','active','sha256','prior')),
                  'full replay')
        m = {k:int(y[k]) for k in KEYS}
        r.require(min(m.values())>=0 and m['positive']==p and m['boundary']==b and
                  m['gather_rest_good']+m['gather_rest_bad'] <= m['gather_rest'] <=
                  m['gather_more']+m['gather_less'] <= m['different'] <= m['scored'] <=
                  m['observations'] <= m['sampled'] <= int(x['decisions']), 'probe arithmetic')
    return {f'{p}-{t}':{k:sum(int(x[k]) for x in records if
            int(x['positive'])==i and int(x['boundary'])==b) for k in KEYS[6:]}
            for i,p in enumerate(('loss','gain')) for b,t in enumerate(('within','transition'))}


def run(parent, cohort, work, jobs, mode):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    roots = feedback.inputs(parent, cohort)
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'meals.cpp')
    start = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        results = [x for batch in pool.map(lambda row: one(exe, work, row), roots) for x in batch]
    r.table(work/'meals.csv', results)
    r.emit(work/'receipt.json', dict(parent=r.digest(parent/'feedback/feedback.csv'), jobs=jobs, mode=mode,
           results=r.digest(work/'meals.csv'), driver=r.digest(Path(__file__)),
           sources=r.digest(exe.with_suffix('.sources')), binary=r.digest(exe),
           build_seconds=start-t0, elapsed=time.monotonic()-start,
           physical_ticks=57600*len(roots)+sum(x['ticks'] for x in results[::4])))
    r.emit(work/'audit.json', check(parent,cohort,work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('work', type=Path)
    cli.add_argument('--mode', choices=('main','alt'), default='main')
    cli.add_argument('--jobs', choices=range(1,10), type=int, default=5)
    a = cli.parse_args()
    run(a.parent.resolve(), a.cohort, a.work.resolve(), a.jobs, a.mode)
