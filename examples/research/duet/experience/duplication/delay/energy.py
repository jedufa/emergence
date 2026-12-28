"""Independent three-phase energy comparison. See ENERGY.md for the assignment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.duplication.delay import run as r

a, check = r.a, r.a.check
ROOT = r.build.opening.REPO


def identity(reference, mode, exe=None):
    """Reuse the previous build with identical transformed inputs, plus this registration."""
    original = (reference/(mode+'.sources')).read_bytes()
    if exe is not None:
        check(r.identity(exe) == original, 'different model or source files')
    for name in ('run.py', 'analyze.py', 'PROTOCOL.md', 'build.py'):
        path = HERE/name
        line = f'{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n'
        check(line.encode('ascii') in original, 'base source drift '+name)
    root = exe.parent/(mode+'-source') if exe else ROOT
    extra = []
    for name in ('ENERGY.md', 'energy.py'):
        path = (HERE/name).relative_to(ROOT)
        data = (ROOT/path).read_bytes()
        check((root/path).read_bytes() == data, 'build copy drift '+name)
        extra.append(f'{sha256(data).hexdigest()}  {path}\n')
    return original + ''.join(extra).encode('ascii')


def validate_main(folder, reference):
    check((folder/'main.sources').read_bytes() == identity(reference, 'main'), 'main sources')
    rows = a.read(folder/'main.csv')
    check([tuple(row[k] for k in a.IDS) for row in rows] == list(assignments()), 'wrong assignment')
    for row in rows:
        a.audit_row(row)
    return rows


def run(folder, reference, mode, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    old = alternate(validate_main(folder, reference)) if mode == 'alt' else None
    keys = [tuple(row[k] for k in a.IDS) for row in old] if old is not None else list(assignments())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        exe = r.build.build(Path(tmp), mode)
        receipt = identity(reference, mode, exe)
        r.save(folder/(mode+'.sources'), receipt)
        print(mode, subprocess.check_output([exe], text=True).strip(), flush=True)
        cases = folder/('work-'+mode+'-'+sha256(receipt).hexdigest())
        cases.mkdir(exist_ok=True)

        def one(key):
            path = cases/('-'.join(map(str, key))+'.csv')
            if not path.exists():
                r.table(path, [r.execute(exe, key, cases)])
            row, = a.read(path)
            check(tuple(row[k] for k in a.IDS) == key, 'cache identity')
            a.audit_row(row)
            return row

        start = time.monotonic()
        results = {}
        futures = {pool.submit(one, key):key for key in keys}
        try:
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                if len(results) % 24 == 0 or len(results) == len(keys):
                    print(mode, len(results), '/', len(keys), round(time.monotonic()-start, 1),
                          's', flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        rows = [results[key] for key in keys]
        check(old is None or old == rows, 'alternate disagreement')
        check(identity(reference, mode) == receipt, 'inputs changed during run')
        r.table(folder/(mode+'.csv'), rows)


def assignments():
    for i in range(96):
        for arm in a.ARMS:
            yield i, 1667100077 + 11801*i, 1677100099 + 11801*i, 3, 'energy', arm


def alternate(rows):
    first = next((x for x in rows if x['arm']=='delay' and x['active']), None)
    return [x for x in rows if x['idx']==0 or x is first]


def indicators(x):
    both_fields = bool(x['normal_active'] and x['novel_active'])
    return dict(sampled=int(x['samples'] > 0),
                changed=int(x['changed'] > 0),
                changed_1pct=int(x['samples'] > 0 and 100*x['changed'] >= x['samples']),
                entered=int(x['active'] > 0),
                normal_active=int(x['normal_active'] > 0),
                both_fields=int(both_fields),
                both_flat_losses=int(both_fields and not x['flat_active'] and not x['novelflat_active']))


def analyze(rows):
    # All totals count events. The summary and paired tests count founder keys.
    summary, totals, challenges, paired = [], [], [], []
    arms = {arm:[x for x in rows if x['arm']==arm] for arm in a.ARMS}
    for arm, group in arms.items():
        labels = dict(arm=arm, assigned=len(group))

        def count(k):
            return sum(x[k] > 0 for x in group)

        def sums(names, prefix=''):
            return {k:sum(x[prefix+k] for x in group) for k in names}

        flags = [indicators(x) for x in group]
        summary.append(dict(**labels, at2400=count('at2400'), at4800=count('at4800'),
                            sampled=count('samples'), changed=count('changed'),
                            changed_1pct=sum(f['changed_1pct'] for f in flags),
                            timing=count('timing'), both=count('both'), entered=count('active'),
                            carriers=count('carriers'), paths=count('paths'), responsive=count('responsive'),
                            late_sampled=count('late_samples'), late_changed=count('late_changed'),
                            late_timing=count('late_timing'), retained=count('retained'),
                            **{b:count(b+'_active') for b in a.BRANCHES},
                            both_fields=sum(f['both_fields'] for f in flags),
                            both_flat_losses=sum(f['both_flat_losses'] for f in flags)))
        totals.append(dict(**labels, **sums((*a.COSTS, *a.EVENTS, *a.CELLS, *a.AUDITS, 'retained')),
                           no_candidate=sum(x['proposals']-x['eligible'] for x in group),
                           boundary_stays=sum(x['eligible']-x['edits'] for x in group)))
        for b in a.BRANCHES:
            ref = 'novel' if b == 'novelflat' else 'normal'
            pairs = [(x[ref+'_active'] > 0, x[b+'_active'] > 0) for x in group]
            challenges.append(dict(**labels, entered=count('active'), reference=ref, branch=b,
                                   survived=count(b+'_active'), both=sum(l and r for l,r in pairs),
                                   lost=sum(l > r for l,r in pairs), gained=sum(l < r for l,r in pairs),
                                   **sums(a.MEASURES, b+'_')))

    for triple in zip(*arms.values(), strict=True):
        entry = {k:triple[0][k] for k in a.IDS[:-1]}
        for x in triple:
            check(all(entry[k]==x[k] for k in a.IDS[:-1]), 'unpaired histories')
            entry.update({x['arm']+'_'+k:v for k,v in indicators(x).items()})
        paired.append(entry)
    tests = [a.exact([p['delay_'+k] for p in paired], [p['sham_'+k] for p in paired], k)
             for k in ('changed_1pct', 'normal_active')]
    return dict(summary=summary, totals=totals, challenges=challenges, paired=paired, tests=tests)


def verify(folder, reference, record=False):
    rows = validate_main(folder, reference)
    check((folder/'alt.sources').read_bytes() == identity(reference, 'alt'), 'alternate sources')
    check(a.read(folder/'alt.csv') == alternate(rows), 'alternate coverage or outcome drift')
    tables = analyze(rows)
    for name, entries in tables.items():
        stream = StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=entries[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(entries)
        path = folder/(name+'.csv')
        data = stream.getvalue().encode('ascii')
        if record:
            r.save(path, data)
        check(path.read_bytes() == data, 'summary drift '+name)
    for x in tables['tests']:
        print(x)
    ticks = sum(x['ticks'] for name in ('totals','challenges') for x in tables[name])
    print(f'Checked 288 histories, 96 founder keys, {ticks:,} world ticks including branches.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', nargs='?', type=Path)
    cli.add_argument('--reference', type=Path, default=HERE/'data')
    cli.add_argument('--jobs', type=int, choices=range(1,10), default=6)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument('--mode', choices=('main','alt'), default='main')
    choice.add_argument('--record', action='store_true')
    choice.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    if args.record or args.verify:
        verify(args.out or HERE/'energy', args.reference, args.record)
    elif args.out is None:
        cli.error('specify an output directory for simulation, or --verify for offline analysis')
    else:
        run(args.out, args.reference, args.mode, args.jobs)

