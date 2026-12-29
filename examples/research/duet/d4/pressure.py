"""Matched pressure histories. Pass a structure directory or an expansion join.

python3 -BS -m examples.research.duet.d4.pressure SOURCE WORK COHORT --jobs 2
Use --audit to verify a published cohort. For a pooled summary, concatenate
the lists returned by records() in cohort order and pass them to summarize().
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from . import audit, functional, garden_verify, run as r, structure
from .run import require

HISTORIES = ('fixed', 'ordered', 'permuted')
TESTS = [(rate, mode) for rate in (8, 16) for mode in ('intact', 'latest')]
FILES = ('settlement.csv', 'development.csv', 'challenges.csv')
DESIGN = r.HERE/'pressure.md'
TOTALS = 'ticks decisions births paid risk gathers earned lost'.split()
PHYSICAL = TOTALS + ['active', 'retained', 'narrow', 'wide']
THRESHOLDS = (96, 144, 192, 384)
SHARED, CYCLE, ENTRY, BALANCED, END = 8448, 2048, 57600, 12288, 14400
EMPTY = sha256(b'').hexdigest()


def schedule(field):
    ordered = 'L'*11 + 'H'*11
    order = sorted(range(1, 21), key=lambda i: sha256(f'd4.pressure.v1/{field}/{i}'.encode()).digest())
    return ('M'*24, ordered+'MM', 'L'+''.join(ordered[i] for i in order)+'HMM')


def hazards(field):
    """Reconstruct native quality ranks independently of the scatter and ring order."""
    ranks = [garden_verify.fold(garden_verify.draw((int(field), 1), 0xd4000001, i, 0)) & 1023
             for i in range(256)]
    return {f'bad_{k}': 4*sum(v < k for v in ranks) for k in THRESHOLDS}


def inputs(source, cohort):
    if cohort != 'pilot':
        return functional.inputs(source, cohort)
    structure.audit(source.parent, cohort, source)
    path = source/'structure.csv'
    return path, [x for x in audit.rows(path) if x['layout'] == 'rotating_scattered']


def extract(folder, parent, raw):
    lines = iter(x.split() for x in raw.decode('ascii').splitlines())
    identity = {k: parent[k] for k in ('seed', 'field')}

    def take(label, columns, name):
        row = next(lines, [])
        require(row[:len(label)] == label, 'native order')
        data = dict(zip(columns + PHYSICAL, map(int, row[len(label):]), strict=True))
        return dict(**identity, **data, sha256=r.digest(folder/name), prior=r.digest(folder/(name+'.prior')))

    start = take(['start'], ['at2400', 'at4800', *(f'bad_{k}' for k in THRESHOLDS)], 'settlement')
    start['prefix'] = r.digest(folder/'prefix')
    dev, tests = [], []
    for i, history in enumerate(HISTORIES):
        tag = str(i)
        bands = schedule(parent['field'])[i]
        head = take(['development', tag, bands], ['middle', 'before_neutral'], tag)
        dev.append(dict(history=history, bands=bands, **head))
        for rate, mode in TESTS:
            latest = int(mode == 'latest')
            extra = ['balanced', 'altered']
            if head['active'] or (i == 0 and rate == 8 and not latest):
                obs = take(['trial', str(rate), str(latest)], extra, f'{i}-{rate}-{latest}')
            else:
                # No fictitious execution after a developmental extinction.
                obs = dict(**identity, **dict.fromkeys(extra + PHYSICAL, 0), sha256='', prior='')
            tests.append(dict(history=history, rate=rate, mode=mode,
                              status='observed' if head['active'] else 'no_entry', **obs))
    require(next(lines, None) is None, 'extra native rows')
    return [start], dev, tests


def one(exe, work, parent):
    folder = work/parent['seed']
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=folder) as temp, (folder/'errors').open('xb') as err:
        raw = subprocess.check_output([exe, temp, parent['seed'], parent['field'],
                                       schedule(parent['field'])[2][:22]], stderr=err, timeout=1800)
        (folder/'output').write_bytes(raw)
        rows = extract(Path(temp), parent, raw)
        validate(parent, rows)
        r.emit(folder/'checked.json', rows)
        return rows


def physical(x, span, prior_count, missing=False):
    t, n, active = x['ticks'], x['decisions'], x['active']
    require(min(x[k] for k in PHYSICAL) >= 0 and t <= span and (not active or t == span)
            and active <= 512 and t <= n <= t*512 and 2*x['births'] <= n
            and max(x['paid'], x['gathers'], x['risk']) <= n
            and x['earned']+x['lost'] <= 7*x['gathers']
            and x['lost'] <= 7*x['risk'] and x['earned'] <= 7*(n-x['risk'])
            and x['retained'] <= min(prior_count, active) and x['narrow'] <= x['wide'] <= active,
            'physical ledger')
    if missing:
        require(not x['sha256'] and not x['prior'] and not any(x[k] for k in PHYSICAL), 'absent trial')
    else:
        require(all(re.fullmatch('[0-9a-f]{64}', x[k]) for k in ('sha256', 'prior'))
                and (x['prior'] == EMPTY) == (active == 0), 'frame coverage')


def validate(parent, tables):
    def numbers(row):
        require(all(row[k] == parent[k] for k in ('seed', 'field')), 'assignment')
        text = {'seed', 'field', 'sha256', 'prior', 'prefix', 'history', 'bands', 'mode', 'status'}
        return {k: v if k in text else int(v) for k, v in row.items()}

    starts, dev, tests = tables
    (start,) = map(numbers, starts)
    physical(start, SHARED, 256)
    require(start['ticks'] > 0 and start['prefix'] == parent['prefix_sha256']
            and all(start[k] == int(parent[k]) and bool(start[k]) == (start['ticks'] > i)
                    for k, i in [('at2400', 2400), ('at4800', 4800)])
            and all(start[k] == v for k, v in hazards(parent['field']).items()), 'settlement or risk')
    branches = {}
    for i, (history, x) in enumerate(zip(HISTORIES, map(numbers, dev), strict=True)):
        require(x['history'] == history and x['bands'] == schedule(parent['field'])[i], 'history')
        physical(x, ENTRY, start['active'])
        require(all(x[k] >= start[k] for k in TOTALS) and
                all(0 <= x[k] <= 512 and bool(x[k]) == (x['ticks'] > SHARED + end*CYCLE)
                    for k, end in [('middle', 11), ('before_neutral', 22)])
                and bool(start['active']) == (x['ticks'] > SHARED)
                and x['active']-x['retained'] <= x['births']-start['births'], 'development')
        if not start['active']:
            require(all(x[k] == start[k] for k in [*PHYSICAL, 'sha256', 'prior']), 'lost before fork')
        branches[history] = x
    trials = {}
    expected = [(h, rate, mode) for h in HISTORIES for rate, mode in TESTS]
    for key, x in zip(expected, map(numbers, tests), strict=True):
        require(key == (x['history'], x['rate'], x['mode']), 'trial order')
        entered = branches[key[0]]['active']
        physical(x, END, entered, not entered and key != expected[0])
        require(x['status'] == ('observed' if entered else 'no_entry')
                and bool(x['ticks']) == bool(entered) and 0 <= x['balanced'] <= 512
                and bool(x['balanced']) == (x['ticks'] > BALANCED)
                and 0 <= x['altered'] <= x['decisions'] and (key[2] == 'latest' or not x['altered'])
                and x['active']-x['retained'] <= x['births'], 'trial exposure')
        trials[key] = x
    d, t = branches['fixed'], trials[expected[0]]
    require(all(int(parent[k]) == t[k]+d[k] for k in TOTALS)
            and all(int(parent['challenge_'+k]) == t[k] for k in TOTALS if 'challenge_'+k in parent)
            and all(int(parent[k]) == n for k, n in [('entry_active', d['active']), ('active', t['active'])])
            and all((parent[k+'_sha256'], parent[k+'_prior_sha256']) == (y['sha256'], y['prior'])
                    for k, y in [('entry', d), ('normal', t)]), 'fixed reference mismatch')
    return start, branches, trials


def planned(start, bands):
    """Total planned hazardous site-ticks, including time after extinction."""
    counts = dict(L=start['bad_96'], M=start['bad_144'], H=start['bad_192'])
    return SHARED*counts['M'] + CYCLE*sum(counts[k] for k in bands)


def summarize(records):
    """A record contains one founder, its three histories and all challenge statuses."""
    def totals(rows):
        return {k: sum(x[k] for x in rows) for k in [*PHYSICAL, 'altered'] if k in rows[0]}

    def occupancy(rows, k='active'):
        return sum(x[k] > 0 for x in rows)

    starts = [x for x, _, _ in records]
    keys = [x[k] for x in starts for k in ('seed', 'field')]
    require(starts and len(set(keys)) == len(keys), 'empty panel or repeated founder/field')
    ticks = sum(x['ticks'] for x in starts)
    summary = {}
    joint = {}
    for history in HISTORIES:
        rows = [dev[history] for _, dev, _ in records]
        ticks += sum(y['ticks']-x['ticks'] for x, y in zip(starts, rows))
        plan = sum(planned(x, y['bands']) for x, y in zip(starts, rows))
        challenges = {}
        joint[history] = {}
        for key in ('balanced', 'active'):
            joint[history][key] = {
                int(x['seed']): int(all(tests[history, rate, 'intact'][key] for rate in (8, 16)))
                for x, _, tests in records}
        for rate, mode in TESTS:
            copies = [t[history, rate, mode] for _, _, t in records]
            ticks += sum(x['ticks'] for x in copies)
            outcomes = dict(totals=totals(copies), balanced=occupancy(copies, 'balanced'),
                            survived=occupancy(copies), narrow=occupancy(copies, 'narrow'),
                            wide=occupancy(copies, 'wide'))
            if mode == 'latest':
                ref = [t[history, rate, 'intact'] for _, _, t in records]
                outcomes.update(losses=sum(bool(x['active']) and not y['active'] for x, y in zip(ref, copies)),
                                rescues=sum(not x['active'] and bool(y['active']) for x, y in zip(ref, copies)),
                                exposed=occupancy(copies, 'altered'))
            challenges[f'{rate}_{mode}'] = outcomes
        summary[history] = dict(planned_bad_site_ticks=plan, middle=occupancy(rows, 'middle'),
                                before_neutral=occupancy(rows, 'before_neutral'),
                                entrants=occupancy(rows), narrow=occupancy(rows, 'narrow'),
                                wide=occupancy(rows, 'wide'), development=totals(rows),
                                joint_balanced=sum(joint[history]['balanced'].values()),
                                joint_terminal=sum(joint[history]['active'].values()), trials=challenges)
    require(summary['ordered']['planned_bad_site_ticks'] == summary['permuted']['planned_bad_site_ticks'],
            'unmatched pressure')
    contrasts = {}
    for left, right in [('permuted', 'ordered'), ('ordered', 'fixed'), ('permuted', 'fixed')]:
        contrasts[left+'_vs_'+right] = {
            k: r.assist.contrast(joint[left][k], joint[right][k], None, False) for k in ('balanced', 'active')}
    return dict(assigned=len(starts), lost_before_fork=len(starts)-occupancy(starts), physical_ticks=ticks,
                settlement=totals(starts), histories=summary, joint_occupancy=contrasts)


def records(source, work, cohort):
    path, parents = inputs(source, cohort)
    receipt = r.assist.load(work/'receipt.json')
    require(receipt['parent'] == r.digest(path) and receipt['cohort'] == cohort
            and receipt['design'] == r.digest(DESIGN)
            and all(receipt[name] == r.digest(work/name) for name in FILES), 'pressure receipt')
    tables = [audit.rows(work/name) for name in FILES]
    sizes = [1, len(HISTORIES), len(HISTORIES)*len(TESTS)]
    require(all(len(t) == n*len(parents) for t, n in zip(tables, sizes)), 'pressure coverage')
    return [validate(x, [t[i*n:(i+1)*n] for t, n in zip(tables, sizes)])
            for i, x in enumerate(parents)]


def check(source, work, cohort):
    return summarize(records(source, work, cohort))


def run(source, work, cohort, mode, jobs):
    require(not work.is_relative_to(r.REPO), 'external directory required')
    path, parents = inputs(source, cohort)
    inputs_before = dict(parent=r.digest(path), driver=r.digest(Path(__file__)), design=r.digest(DESIGN),
                         native=r.digest(r.HERE/'pressure.cpp'))
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work, mode, 'pressure.cpp')
    start = time.monotonic()
    tables = [[] for _ in FILES]
    with ThreadPoolExecutor(jobs) as pool:
        for i, group in enumerate(pool.map(lambda row: one(exe, work, row), parents), 1):
            for table, rows in zip(tables, group, strict=True):
                table.extend(rows)
            if i % 8 == 0:
                print(i, '/', len(parents), round(time.monotonic()-start, 1), flush=True)
    for name, table in zip(FILES, tables):
        r.table(work/name, table)
    r.emit(work/'receipt.json', dict(**inputs_before, cohort=cohort, mode=mode, jobs=jobs,
           sources=r.digest(exe.with_suffix('.sources')),
           binary=r.digest(exe), build_seconds=start-t0, elapsed=time.monotonic()-start,
           **{name: r.digest(work/name) for name in FILES}))
    r.emit(work/'audit.json', check(source, work, cohort))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, help='structure folder or complete expansion join folder')
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=('pilot', 'discovery', 'replication', *(f'b{i:02}' for i in range(1, 17))))
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=1)
    cli.add_argument('--audit', action='store_true', help='read archived results only')
    args = cli.parse_args()
    paths = args.source.resolve(), args.work.resolve(), args.cohort
    if args.audit:
        result = check(*paths)
        require(result == r.assist.load(args.work/'audit.json'), 'summary drift')
        print(json.dumps(result, sort_keys=True))
    else:
        run(*paths, args.mode, args.jobs)
