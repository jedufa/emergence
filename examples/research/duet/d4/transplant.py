"""Match environment donors to recipient states without introducing new founders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import subprocess
import time

from . import run as r
from . import audit
from .histories import COLS, HISTORIES, TESTS

SIZE = 265472
TEST = ('front', 'remap')


def plan(parent, cohort, history):
    base, review = audit.read(parent, cohort)
    audit.audit(parent, cohort, history, 'histories')
    rows = audit.rows(history/'histories.csv')
    held = {(x['seed'], x['history'], x['test']): x for x in rows}
    keys = [x for x in base if x['arm']=='combined' and
            all(int(held[x['seed'], h, 'development']['active']) for h in HISTORIES)]
    return keys, held, review


def material(path, row):
    body = path.read_bytes()
    r.require(r.sha256(body).hexdigest() == row['sha256'] and
              r.digest(path.with_suffix('.prior')) == row['prior'], 'parent frame mismatch')
    return body


def transplant(donor, recipient):
    result = bytearray(recipient)
    for a, b in ((6*8, 10*8), (19*8, 22*8), (2240, 23744)):
        result[a:b] = donor[a:b]
    return bytes(result)


def one(exe, work, history, held, task):
    root, recipient = task
    seed = root['seed']
    out = work/(seed+'-'+recipient)
    out.mkdir()
    entries = {h: material(history/(seed+'-'+h)/'entry', held[seed, h, 'development'])
               for h in HISTORIES}
    packet = b''.join(x[:SIZE] for x in entries.values())
    with (out/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, out, seed, root['field'], str(HISTORIES.index(recipient))],
                                      timeout=720, stderr=err, input=packet)
    (out/'output').write_bytes(raw)
    for name in ('prefix', 'state1'):
        r.require(r.digest(out/name) == root[name+'_sha256'], 'shared parent mismatch')
    ref = held[seed, recipient, 'development']
    r.require(material(out/'entry', ref) == entries[recipient], 'recipient drift')
    lines = iter(csv.reader(io.StringIO(raw.decode('ascii'))))
    r.require(next(lines) == ['-1', *(ref[k] for k in COLS)], 'development counters')
    result = []
    for i, donor in enumerate(HISTORIES):
        cross = out/f'{i}-cross'
        same = transplant(entries[donor], entries[recipient])
        r.require(cross.read_bytes() == same and r.digest(cross.with_suffix('.prior')) == ref['prior'],
                  'transplant verification')
        for k in (3, 4):
            code, *numbers = next(lines)
            r.require(code == str(k), 'test index')
            path = out/f'{i}-{k}'
            result.append(dict(seed=seed, field=root['field'], recipient=recipient, donor=donor,
                          test=TESTS[k], **dict(zip(COLS, numbers, strict=True)),
                          cross=r.digest(cross), sha256=r.digest(path), prior=r.digest(path.with_suffix('.prior'))))
    r.require(next(lines, None) is None, 'extra results')
    return result


def summarize(roots, held, folder):
    records = audit.rows(folder/'transplant.csv')
    keys = [x['seed'] for x in roots]
    expected = [(s, a, b, t) for s in keys for a in HISTORIES for b in HISTORIES for t in TEST]
    r.require([(x['seed'], x['recipient'], x['donor'], x['test']) for x in records] == expected, 'coverage')
    score, crossed = {}, {}
    for x, key in zip(records, expected, strict=True):
        s, a, b, t = key
        e = held[s, a, 'development']
        r.require(x['field'] == e['field'] and crossed.setdefault((s,a,b), x['cross']) == x['cross'],
                  'recipient identity')
        audit.check_history(dict(x, status='observed'), dict(at4800=1))
        if a == b:
            original = held[s, a, t]
            r.require(all(original[k] == x[k] for k in (*COLS, 'sha256', 'prior')) and
                      x['cross'] == e['sha256'], 'self-transplant drift')
        score[key] = int(int(x['active']) > 0)

    def difference(t, h, recipient):
        def count(s, a):
            return sum(score[s, a, b, t] if recipient else score[s, b, a, t] for b in HISTORIES)
        delta = [count(s, h)-count(s, 'fixed') for s in keys]
        return dict(higher=sum(x > 0 for x in delta), lower=sum(x < 0 for x in delta),
                    tied=delta.count(0), mean=sum(delta)/(3*len(keys)))

    return {t: dict(origins=len(keys), occupied={a: {b: sum(score[s, a, b, t] for s in keys)
                    for b in HISTORIES} for a in HISTORIES},
                    recipient={h: difference(t, h, True) for h in HISTORIES[1:]},
                    donor={h: difference(t, h, False) for h in HISTORIES[1:]}) for t in TEST}


def check(parent, cohort, history, folder):
    roots, held, report = plan(parent, cohort, history)
    receipt = json.loads((folder/'receipt.json').read_text())
    r.require(receipt['parent'] == report['results_sha256'] and
              receipt['histories'] == r.digest(history/'histories.csv') and
              receipt['results'] == r.digest(folder/'transplant.csv') and
              receipt['design'] == r.digest(r.HERE/'TRANSPLANT.md'), 'provenance')
    return summarize(roots, held, folder)


def run(parent, cohort, history, work, mode, jobs):
    r.require(not work.is_relative_to(r.REPO), 'external workspace required')
    roots, held, report = plan(parent, cohort, history)
    tasks = [(x, h) for x in roots for h in HISTORIES]
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'transplant.cpp')
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, block in enumerate(pool.map(lambda task: one(exe, work, history, held, task), tasks), 1):
            results.extend(block)
            if i%6 == 0 or i == len(tasks):
                print(i, '/', len(tasks), round(time.monotonic()-start, 1), flush=True)
    r.table(work/'transplant.csv', results)
    r.emit(work/'receipt.json', dict(parent=report['results_sha256'], mode=mode, jobs=jobs,
           histories=r.digest(history/'histories.csv'), results=r.digest(work/'transplant.csv'),
           driver=r.digest(Path(__file__)), sources=r.digest(exe.with_suffix('.sources')),
           design=r.digest(r.HERE/'TRANSPLANT.md'), binary=r.digest(exe),
           build_seconds=start-t0, elapsed=time.monotonic()-start,
           physical_ticks=57600*len(tasks)+sum(int(x['ticks']) for x in results)))
    r.emit(work/'audit.json', check(parent, cohort, history, work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('history', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=5)
    a = cli.parse_args()
    run(a.parent.resolve(), a.cohort, a.history.resolve(), a.work.resolve(), a.mode, a.jobs)
