"""Single-step scoring interventions in every rotating scattered entrant."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from . import audit, exceptions, run as r

NAMES = 'replay latest two three six constant without_loss without_gain without_bite'.split()
COLS = [*audit.COLS, 'probes', 'altered', 'first', 'uid', 'before', 'after', 'amount']


def one(exe, work, root):
    dest = work/root['seed']
    dest.mkdir()
    with (dest/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, dest, root['seed'], root['field'], '3'], stderr=err, timeout=720)
    (dest/'output').write_bytes(raw)
    for name in ('prefix','entry','entry.prior'):
        r.require(r.digest(dest/name) == root[name.replace('.', '_')+'_sha256'], 'parent frame')
    values = []
    for (shift, i), line in zip([(s,j) for s in (0,1) for j in range(len(NAMES))],
                                raw.decode('ascii').splitlines(), strict=True):
        a,b,*counts = map(int,line.split())
        r.require((a,b)==(shift,i), 'arm pairing')
        frame = dest/f'{shift}-{i}'
        values.append(dict(seed=root['seed'], field=root['field'], shift=shift, trial=NAMES[i],
                           **dict(zip(COLS, counts, strict=True)), sha256=r.digest(frame),
                           prior=r.digest(frame.with_suffix('.prior'))))
    return values


def inputs(parent, cohort):
    exceptions.check(parent, cohort, parent/'exceptions')
    return [x for x in exceptions.entrants(parent, cohort) if x['layout']=='rotating_scattered']


def check(parent, cohort, folder):
    roots = inputs(parent, cohort)
    spec = json.loads((folder/'receipt.json').read_text())
    r.require(spec['parent'] == r.digest(parent/'exceptions/exceptions.csv') and
              spec['design'] == r.digest(r.HERE/'FEEDBACK.md') and
              spec['results'] == r.digest(folder/'feedback.csv'), 'feedback receipt')
    ref = {(x['seed'], x['trial']): x for x in audit.rows(parent/'exceptions/exceptions.csv')
           if x['layout']=='rotating_scattered'}
    records = audit.rows(folder/'feedback.csv')
    expected = [(root,s,t) for root in roots for s in ('0','1') for t in NAMES]
    for (root,s,t), x in zip(expected, records, strict=True):
        r.require((x['seed'], x['field'], x['shift'], x['trial']) ==
                  (root['seed'], root['field'], s, t), 'assignment')
        audit.check_history(dict(x, test='challenge', status='observed'), root)
        changed = int(x['first'])
        r.require(0 <= int(x['altered']) <= int(x['probes']) <= int(x['decisions']) and
                  -1 <= changed < int(x['ticks']), 'readout ledger')
        if changed != -1:
            r.require(0 <= int(x['before']) <= 6 and 0 <= int(x['after']) <= 6 and
                      x['before'] != x['after'] and int(x['uid'])>0 and int(x['altered'])>0,
                      'action split')
            if t.startswith('without'):
                amount = int(x['amount'])
                r.require(amount and (t!='without_gain' or amount>0)
                          and (t!='without_loss' or amount<0), 'bite trigger')
        if t in NAMES[:2] or changed == -1:
            name = ('shift' if int(s) else 'intact')
            if t=='latest':
                name = 'shift_latest' if int(s) else 'latest'
            original = ref[x['seed'], name]
            r.require(all(original[k]==x[k] for k in (*audit.COLS,'sha256','prior')), 'control drift')
        if t=='replay':
            r.require(changed == -1 and x['altered']=='0', 'replay changed')
    return {t:[audit.bits([x for x in records if x['trial']==t and x['shift']==s])
               for s in ('0','1')] for t in NAMES}


def run(parent, cohort, work, mode, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    roots = inputs(parent, cohort)
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'feedback.cpp')
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, block in enumerate(pool.map(lambda row: one(exe, work, row), roots), 1):
            results.extend(block)
            print(i, '/', len(roots), round(time.monotonic()-start, 1), flush=True)
    r.table(work/'feedback.csv', results)
    r.emit(work/'receipt.json', dict(parent=r.digest(parent/'exceptions/exceptions.csv'), jobs=jobs, mode=mode,
           results=r.digest(work/'feedback.csv'), driver=r.digest(Path(__file__)),
           sources=r.digest(exe.with_suffix('.sources')), design=r.digest(r.HERE/'FEEDBACK.md'),
           binary=r.digest(exe), build_seconds=start-t0, elapsed=time.monotonic()-start,
           physical_ticks=57600*len(roots)+sum(x['ticks'] for x in results)))
    r.emit(work/'audit.json', check(parent, cohort, work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('work', type=Path)
    cli.add_argument('--mode', choices=('main','alt'), default='alt')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=5)
    a = cli.parse_args()
    run(a.parent.resolve(), a.cohort, a.work.resolve(), a.mode, a.jobs)
