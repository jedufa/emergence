"""Follow every nonreference entrant from the geometry comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from . import run as r
from . import audit, structure

TRIALS = ('intact', 'latest', 'zero', 'shift', 'shift_latest', 'shift_zero')


def entrants(parent, cohort):
    source = parent/'structure'
    structure.audit(parent, cohort, source)
    return [x for x in audit.rows(source/'structure.csv')
            if x['layout'] != 'fixed' and int(x['entry_active'])]


def one(exe, work, root):
    key = root['layout']
    dest = work/(root['seed']+'-'+key)
    dest.mkdir()
    with (dest/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, dest, root['seed'], root['field'],
                   str(structure.LAYOUTS.index(key))], stderr=err, timeout=600)
    (dest/'output').write_bytes(raw)
    for name in structure.FRAMES[:3]:
        r.require(r.digest(dest/name) == root[name.replace('.', '_')+'_sha256'], 'entry mismatch')
    values = []
    for i, line in zip(range(6), raw.decode('ascii').splitlines(), strict=True):
        code, *numbers = line.split()
        r.require(code == str(i), 'test index')
        x = dict(zip([*audit.COLS,'altered'], numbers, strict=True))
        values.append(dict(seed=root['seed'], field=root['field'], layout=key, trial=TRIALS[i], **x,
                           sha256=r.digest(dest/str(i)), prior=r.digest(dest/(str(i)+'.prior'))))
    return values


def check(parent, cohort, folder):
    roots = entrants(parent, cohort)
    spec = json.loads((folder/'receipt.json').read_text())
    r.require(spec['parent'] == r.digest(parent/'structure/structure.csv') and
              spec['design'] == r.digest(r.HERE/'EXCEPTIONS.md') and
              spec['results'] == r.digest(folder/'exceptions.csv'), 'exception provenance')
    data = audit.rows(folder/'exceptions.csv')
    r.require(len(data)==len(roots)*6, 'entrant count')
    for i, root in enumerate(roots):
        block = data[i*6:i*6+6]
        for x, name in zip(block, TRIALS, strict=True):
            r.require(x['trial']==name and all(x[k]==root[k] for k in ('seed','field','layout')),
                      'assignment')
            audit.check_history(dict(x, test='challenge', status='observed'), root)
            r.require(0 <= int(x['altered']) <= int(x['decisions']) and
                      (name not in ('intact','shift') or x['altered']=='0'), 'intervention')
        x = block[0]
        r.require((x['sha256'],x['prior'],x['active']) ==
                  (root['normal_sha256'],root['normal_prior_sha256'], root['active'])
                  and all(x[k]==root['challenge_'+k] for k in ('decisions','ticks','births','risk')),
                  'intact replay')
    return {k: {t: audit.bits([x for x in data if x['layout']==k and x['trial']==t]) for t in TRIALS}
            for k in structure.LAYOUTS[1:] if any(x['layout']==k for x in data)}


def run(parent, cohort, work, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    roots = entrants(parent, cohort)
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, 'main', 'exceptions.cpp')
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, block in enumerate(pool.map(lambda row: one(exe, work, row), roots), 1):
            results.extend(block)
            print(i, '/', len(roots), round(time.monotonic()-start, 1), flush=True)
    r.table(work/'exceptions.csv', results)
    r.emit(work/'receipt.json', dict(parent=r.digest(parent/'structure/structure.csv'), jobs=jobs,
           results=r.digest(work/'exceptions.csv'), driver=r.digest(Path(__file__)),
           sources=r.digest(exe.with_suffix('.sources')), design=r.digest(r.HERE/'EXCEPTIONS.md'),
           binary=r.digest(exe), build_seconds=start-t0, elapsed=time.monotonic()-start,
           physical_ticks=57600*len(roots)+sum(int(x['ticks']) for x in results)))
    r.emit(work/'audit.json', check(parent, cohort, work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('work', type=Path)
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=3)
    a = cli.parse_args()
    run(a.parent.resolve(), a.cohort, a.work.resolve(), a.jobs)
