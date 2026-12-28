"""Frozen delay study. Atomic per-case receipts and no scientific early stopping."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.duplication.delay import analyze as a, build

BASE = HERE.parent
CONTROLS = [(0, k, k, 2, law, 'ordinary') for k, law in
            ((3957669562, 'energy'), (2936007318, 'intake'))]


def save(path, data):
    if path.exists():
        a.check(path.read_bytes() == data, 'changed receipt '+path.name)
        return
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def table(path, rows):
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=a.HEADER, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    save(path, stream.getvalue().encode('ascii'))


def identity(exe):
    root = exe.parent/(exe.name+'-source')
    path = HERE.relative_to(build.opening.REPO)/'study.cpp'
    names = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM', path],
                                    cwd=root, text=True).replace('\\\n',' ').split()[1:]
    paths = {(root/name).resolve().relative_to(root) for name in names}
    paths.update((HERE/name).relative_to(build.opening.REPO)
                 for name in ('run.py','analyze.py','PROTOCOL.md','build.py'))
    return ''.join(f'{sha256((root/p).read_bytes()).hexdigest()}  {p}\n'
                   for p in sorted(paths)).encode('ascii')


def execute(exe, key, work):
    i, seed, field, period, sense, arm = key
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'frame'
        line = f'{seed} {field} {period} {3 if sense=="intake" else 0} {a.ARMS.index(arm)}\n'
        r = subprocess.run([exe, path], input=line, text=True, capture_output=True)
        if r.returncode:
            (work/'failure.txt').write_text(line+r.stdout+r.stderr)
            raise RuntimeError(f'{key}: {r.stderr[-800:]}')
        vals = list(map(int, r.stdout.strip().split(',')))
        a.check(vals[0] == seed, 'seed mismatch')
        files = [Path(str(path)+suffix) for suffix in ('', '.entry', '.0','.1','.2','.3','.4','.memory')]
        hashes = [sha256(f.read_bytes()).hexdigest() for f in files]
        a.check(all(f.stat().st_size>=265472 for f in files[:-1]), 'short endpoint')
        row = dict(zip(a.HEADER, [*key,*vals[1:],*hashes], strict=True))
        a.audit_row(row)
        return row


def verify_controls(rows):
    for r, k, path in zip(rows, CONTROLS, (BASE/'data/panel.csv',BASE/'feedback/data/panel.csv'),
                          strict=True):
        a.check(tuple(r[x] for x in a.IDS) == k, 'control assignment')
        with path.open() as f:
            old, = [v for v in csv.DictReader(f) if int(v['seed']) == k[1] and
                    (v.get('mode')=='1' or v.get('arm')=='intake')]
        for name in ('at2400','at4800','ticks','decisions','births','paid','active','width',
                     'prefix_sha256','entry_sha256','normal_sha256','normal_active','normal_ticks',
                     'normal_decisions','normal_births','normal_paid','normal_altered'):
            a.check(str(r[name]) == old[name], f'{name} drift on {k}')
        if k[4]=='intake':
            a.check(str(r['changed']) == old['replaced'], 'archived action probe')


def run(folder, mode, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        exe = build.build(Path(tmp), mode)
        save(folder/(mode+'.sources'), identity(exe))
        print(mode,subprocess.check_output([exe], text=True).strip(),flush=True)
        cases = folder/('work-'+mode)
        cases.mkdir(exist_ok=True)

        def one(key):
            dest = cases/('-'.join(map(str,key))+'.csv')
            if not dest.exists():
                table(dest, [execute(exe,key,cases)])
            row, = a.read(dest)
            a.check(tuple(row[k] for k in a.IDS)==key, 'cached key')
            a.audit_row(row)
            return row

        controls = list(pool.map(one, CONTROLS))
        verify_controls(controls)
        table(folder/('controls-'+mode+'.csv'), controls)
        print(mode, 'archived controls reproduced',flush=True)
        keys = list(a.assignments())
        if mode=='alt':
            old = a.read(folder/'main.csv')
            a.check([tuple(r[k] for k in a.IDS) for r in old]==keys, 'reference order')
            first = next((r for r in old if r['idx']>=12 and r['arm']=='delay' and r['active']),None)
            chosen = [r for r in old if (r['idx']==0 and r['period']==2 and r['sensor']=='energy')
                      or r['idx']==12 or r is first]
            repeated = list(pool.map(one,[tuple(r[k] for k in a.IDS) for r in chosen]))
            a.check(chosen==repeated, 'alternate disagreement')
            table(folder/'alt.csv', repeated)
            print('verified alternate subset',len(chosen),flush=True)
            return
        start = time.monotonic()
        results = {}
        for group in (keys[:216],keys[216:]):
            futures = {pool.submit(one,key):key for key in group}
            try:
                for f in as_completed(futures):
                    results[futures[f]]=f.result()
                    if len(results)%24==0:
                        print(len(results),'of',len(keys),'elapsed',round(time.monotonic()-start,1),flush=True)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
            table(folder/('pilot.csv' if len(results)==216 else 'main.csv'),
                  [results[k] for k in keys if k in results])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--mode',choices=('main','alt'),default='main')
    cli.add_argument('--jobs',type=int,choices=range(1,10),default=6)
    args=cli.parse_args()
    run(args.out,args.mode,args.jobs)
