"""Recompute the registered delay study from its two CSVs, without simulation.

Default: verify all derived tables byte for byte. --record creates missing
tables after validating all input rows and checking any existing tables.
"""
import argparse
import csv
from fractions import Fraction
from io import StringIO
from math import comb
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ARMS = ('ordinary', 'sham', 'delay')
BRANCHES = ('normal', 'cut', 'flat', 'novel', 'novelflat')
COSTS = ('ticks', 'decisions', 'births', 'paid', 'exposure', 'extra')
EVENTS = ('opportunities', 'proposals', 'eligible', 'edits', 'expressed', 'inherited')
AUDITS = ('samples', 'changed', 'timing', 'both', 'late_samples', 'late_changed', 'late_timing')
CELLS = ('active', 'width', 'slots', 'carriers', 'paths', 'responsive')
IDS = ('idx', 'seed', 'field', 'period', 'sensor', 'arm')
HASHES = tuple(k+'_sha256' for k in ('prefix', 'entry', *BRANCHES, 'memory'))
MEASURES = ('active', *COSTS, 'altered')
HEADER = (*IDS, 'at2400', 'at4800', *COSTS, *EVENTS, *CELLS, *AUDITS, 'retained',
          *(b+'_'+k for b in BRANCHES for k in MEASURES), *HASHES)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def assignments():
    # Independently enumerate the registration rather than inferring groups from data.
    for i in range(108):
        for p in ((2, 3, 4) if i < 12 else (3,)):
            for sense in (('energy', 'intake') if i < 12 else ('intake',)):
                for arm in ARMS:
                    yield (i, 1647100013 + 11801*i, 1657100033 + 11801*i, p, sense, arm)


def read(path):
    with path.open(newline='', encoding='ascii') as f:
        rows = csv.DictReader(f, strict=True)
        check(tuple(rows.fieldnames or ()) == HEADER, f'{path.name} header')
        result = []
        for row in rows:
            check(None not in row and None not in row.values(), f'column count at {rows.line_num}')
            for k, v in row.items():
                if k in HASHES:
                    check(re.fullmatch('[0-9a-f]{64}', v), f'bad {k} at {rows.line_num}')
                elif k not in ('sensor', 'arm'):
                    check(re.fullmatch('0|[1-9][0-9]*', v), f'bad {k} at {rows.line_num}')
                    row[k] = int(v)
            result.append(row)
        return result


def audit_row(r):
    def require(ok, what):
        check(ok, f'{tuple(r[k] for k in IDS)}: {what}')

    def costs(prefix, horizon):
        t, d, n, paid, rows, extra = (r[prefix+k] for k in COSTS)
        require(t <= horizon and t <= d <= 512*t, prefix+'time')
        require(n <= d and paid <= d, prefix+'events')
        # At width w, at most 2*(2w + w*(w-1)/2) extra slots, w <= 6.
        require(rows <= 6*d and extra <= 9*rows and paid <= rows+extra, prefix+'price')
        if r['arm'] == 'ordinary':
            require(not extra, prefix+'unexpected storage')

    costs('', 57600)
    require(r['ticks'] > 0 and (not r['active'] or r['ticks'] == 57600), 'duration')
    for t in (2400, 4800):
        n = r['at'+str(t)]
        require(n <= 512 and bool(n) == (r['ticks'] > t), f'population at {t}')
    require(r['opportunities'] == (0 if r['arm']=='ordinary' else 2*r['births']), 'opportunities')
    require(r['edits'] <= r['eligible'] <= r['proposals'] <= r['opportunities'], 'attrition')
    require(r['expressed'] <= r['edits'] and r['inherited'] <= 54*r['births'], 'transmission')
    active, width, slots, carriers, paths, responsive = (r[k] for k in CELLS)
    require(responsive <= paths <= min(active, width) and active <= 512, 'paths')
    require(width <= 6*active and carriers <= min(active, slots) and
            slots <= min(9*width, 54*carriers), 'entry cells')
    require(r['retained'] <= r['normal_active'], 'retention')
    if r['arm'] == 'ordinary':
        require(not (slots or r['retained'] or r['inherited']), 'ordinary delays')

    for b in BRANCHES:
        costs(b+'_', 14400)
        n, t, d = (r[b+'_'+k] for k in ('active', 'ticks', 'decisions'))
        require(bool(t) == bool(active) and n <= 512 and (not n or t == 14400), b+' duration')
        altered = r[b+'_altered']
        require(altered <= d, b+' changed scores')
        if b in ('normal', 'novel') or (b in ('flat', 'novelflat') and r['arm'] != 'delay'):
            require(not altered, b+' inactive intervention')
        if not t:
            require(r[b+'_sha256'] == r['entry_sha256'], b+' empty fork')
        elif not altered and b not in ('normal', 'novel'):
            ref = 'novel' if b == 'novelflat' else 'normal'
            require(all(r[b+'_'+k] == r[ref+'_'+k] for k in (*MEASURES, 'sha256')),
                    b+' intact replay')

    for prefix, stage, start in (('', '', 50400), ('late_', 'normal_', 57600+10800)):
        samples, changed, timing = (r[prefix+k] for k in ('samples', 'changed', 'timing'))
        end = r[stage+'ticks'] + (57600 if stage else 0)
        visits = len(range(start + (7-start) % 19, end, 19))
        require(visits <= samples <= min(512*visits, r[stage+'decisions']), prefix+'sampling')
        require(max(changed, timing) <= samples, prefix+'winner counts')
        require(not timing or r['arm']=='delay', prefix+'inactive timing')
    require(r['both'] <= min(r['changed'], r['timing']) and
            r['changed'] + r['timing'] - r['both'] <= r['samples'], 'overlap')


def validate(folder):
    main = read(folder/'main.csv')
    check([tuple(r[k] for k in IDS) for r in main] == list(assignments()), 'assignment/order drift')
    for r in main:
        audit_row(r)
    first = next((r for r in main if r['idx'] >= 12 and r['arm']=='delay' and r['active']), None)
    alternate = [r for r in main if (r['idx']==0 and r['period']==2 and r['sensor']=='energy')
                 or r['idx']==12 or r is first]
    check(read(folder/'alt.csv') == alternate, 'alternate coverage or outcome drift')
    return main


def number(x):
    return format(float(x), '.12g')


def exact(left, right, outcome):
    """Two-sided conditional binomial test. Ties count in risk, not the tail."""
    pairs = list(zip(left, right, strict=True))
    n = len(pairs)
    check(n == 96, 'confirmation denominator')
    wins = sum(a > b for a, b in pairs)
    losses = sum(a < b for a, b in pairs)
    both = sum(a and b for a, b in pairs)
    d = wins + losses
    tail = sum(comb(d, i) for i in range(min(wins, losses)+1))
    raw = min(Fraction(1), Fraction(2*tail, 1 << d))
    adjusted = min(Fraction(1), 2*raw)
    return dict(outcome=outcome, assigned=n, delay=both+wins, sham=both+losses,
                delay_only=wins, sham_only=losses, both=both, neither=n-d-both,
                difference_pp=number(Fraction(100*(wins-losses), n)),
                raw=number(raw), adjusted=number(adjusted),
                favorable=int(wins > losses and adjusted < Fraction(1, 20)))


def analyze(folder):
    main = validate(folder)
    summary, development, challenges, paired = [], [], [], []
    groups = {}
    for r in main:
        key = ('pilot' if r['idx'] < 12 else 'confirmation', r['period'], r['sensor'], r['arm'])
        groups.setdefault(key, []).append(r)
    for (panel, period, sensor, arm), rows in groups.items():
        labels = dict(panel=panel, period=period, sensor=sensor, arm=arm, assigned=len(rows))

        def count(k):
            return sum(r[k] > 0 for r in rows)

        def totals(names, prefix=''):
            return {k:sum(r[prefix+k] for r in rows) for k in names}

        summary.append(dict(**labels, at2400=count('at2400'), at4800=count('at4800'),
                            sampled=count('samples'), changed=count('changed'), timing=count('timing'),
                            both=count('both'), entered=count('active'), carriers=count('carriers'),
                            paths=count('paths'), responsive=count('responsive'),
                            late_sampled=count('late_samples'), late_changed=count('late_changed'),
                            late_timing=count('late_timing'), retained=count('retained'),
                            **{b:count(b+'_active') for b in BRANCHES}))
        development.append(dict(**labels, **totals((*COSTS, *EVENTS, *CELLS, *AUDITS, 'retained')),
                                no_candidate=sum(r['proposals']-r['eligible'] for r in rows),
                                boundary_stays=sum(r['eligible']-r['edits'] for r in rows)))
        for b in BRANCHES:
            ref = 'novel' if b == 'novelflat' else 'normal'
            pairs = [(r[ref+'_active'] > 0, r[b+'_active'] > 0) for r in rows]
            challenges.append(dict(**labels, entered=count('active'), reference=ref, branch=b,
                                   survived=count(b+'_active'),
                                   lost=sum(a > c for a,c in pairs), gained=sum(a < c for a,c in pairs),
                                   **totals(MEASURES, b+'_')))

    # One row per matched triple, including deaths and unobserved audit windows.
    for i in range(0, len(main), 3):
        triple = main[i:i+3]
        entry = {k:triple[0][k] for k in IDS[:-1]}
        entry['panel'] = 'pilot' if entry['idx'] < 12 else 'confirmation'
        for k in ('samples', 'changed', 'active', 'normal_active'):
            for r in triple:
                entry[r['arm']+'_'+k] = int(r[k] > 0)
        paired.append(entry)
    confirm = [r for r in paired if r['panel']=='confirmation']
    tests = [exact([r['delay_'+k] for r in confirm], [r['sham_'+k] for r in confirm], k)
             for k in ('changed', 'normal_active')]
    return dict(summary=summary, totals=development, challenges=challenges, paired=paired, tests=tests)


def verify(folder, record=False):
    tables = analyze(folder)
    missing = {}
    for name, rows in tables.items():
        path = folder/(name+'.csv')
        text = StringIO(newline='')
        out = csv.DictWriter(text, fieldnames=rows[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
        data = text.getvalue().encode('ascii')
        if path.exists():
            check(path.read_bytes() == data, f'{name} drift')
        else:
            check(record, f'missing {name}')
            missing[path] = data
    for path, data in missing.items():
        with path.open('xb') as f:
            f.write(data)
    for row in tables['tests']:
        print(row)
    ticks = sum(r['ticks'] for name in ('totals', 'challenges') for r in tables[name])
    print(f'Checked 504 histories, 108 founder keys, {ticks:,} world ticks including branches.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=HERE/'data')
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    verify(args.data, args.record)
