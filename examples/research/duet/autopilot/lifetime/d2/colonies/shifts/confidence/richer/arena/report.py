"""Reconcile every terminal count and compute the registered label contrasts."""
import argparse
import csv
from hashlib import sha256
import io
from itertools import combinations

from . import generate as g

check, v = g.check, g.v
IDS = range(g.START, g.START+g.COUNT)


def validate(row):
    a = row
    check(all(type(a[k]) is int and a[k] >= 0 for k in g.FIELDS[3:]), 'terminal counts')
    n = a['focal']+a['other']
    check(0 <= n <= 256 and 1 <= a['ticks'] <= 8192 and (a['ticks']==8192 or n==0),
          'terminal occupancy')
    check(n == 256+a['births']-a['deaths']-a['displaced'], 'population balance')
    check(a['focal'] == 128+a['focal_births']-a['focal_deaths']-a['focal_displaced']
          and all(a['focal_'+k] <= a[k] for k in ('births','deaths','displaced')), 'label balance')
    for size, stored in ((a['focal'], a['focal_energy']), (a['other'], a['energy']-a['focal_energy'])):
        check(size <= stored <= 127*size, 'living energy')
    check(a['displaced'] <= a['dropped'] <= 127*a['displaced'] and a['excess'] <= 9*a['deaths'],
          'energy lost')
    check(256 <= a['choices'] <= 256*a['ticks'] and a['bad'] <= a['takes'] <= a['choices']
          and max(a['flips'], a['shocks']) <= a['choices']-a['gaps']
          and (a['regime']=='exposed' or not a['shocks']), 'choice counts')
    good = a['takes']-a['bad']
    check(a['energy'] == 64*256 + 9*good - 10*a['bad'] - (a['choices']-a['takes'])
          + a['excess'] - a['dropped'], 'energy balance')


def load(raw):
    source = csv.DictReader(io.StringIO(raw.decode('ascii')))
    check(source.fieldnames == g.FIELDS, 'header')
    data = {}
    for row in source:
        check(None not in row and None not in row.values(), 'malformed row')
        for key in ('arena', *g.FIELDS[3:]):
            row[key] = int(row[key])
        key = row['arena'], row['regime'], row['rival']
        check(key not in data, 'duplicate terminal row')
        validate(row)
        data[key] = row
    check(list(data)==[(i, s, p) for i in IDS for s in g.REGIMES for p in g.RIVALS], 'assignment set')
    return data


def cell(rows):
    outcome = dict(empty=0, focal_fixed=0, rival_fixed=0, mixed=0)
    for r in rows:
        x, y = r['focal'], r['other']
        key = ('mixed' if y else 'focal_fixed') if x else ('rival_fixed' if y else 'empty')
        outcome[key] += 1
    d = [r['focal']-r['other'] for r in rows]
    return dict(endpoints=outcome, focal_minus_rival=v.compare(d),
                totals={k: sum(r[k] for r in rows) for k in g.FIELDS[3:]}), d


def differences(series):
    return {i+'_minus_'+j: v.compare([x-y for x, y in zip(series[i], series[j], strict=True)])
            for i, j in combinations(series, 2)}


def report():
    raw = (g.HERE/'terminal.csv').read_bytes()
    data = load(raw)
    cells, effects, paired = {}, {}, {}
    for s in g.REGIMES:
        cells[s], effects[s] = {}, {}
        for p in g.RIVALS:
            cells[s][p], effects[s][p] = cell([data[i,s,p] for i in IDS])
        paired[s] = differences(effects[s])
    regimes = {p: differences({s: effects[s][p] for s in g.REGIMES}) for p in g.RIVALS}
    return dict(assignments=len(data), matched_ids=len(IDS), first=IDS.start, last=IDS.stop-1,
                terminal_sha256=sha256(raw).hexdigest(),
                table_codes=dict(zip(g.RIVALS, g.codes(), strict=True)),
                source_sha256={k: sha256(g.driver(alt).encode()).hexdigest()
                               for k, alt in (('O3',False), ('O2_SPLIT_EARLY',True))},
                cells=cells, paired_by_rival=paired, paired_by_regime=regimes)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write', action='store_true')
    out = report()
    v.r.save(g.HERE/'results.json', out, cli.parse_args().write)
    for s, arms in out['cells'].items():
        for p, r in arms.items():
            print(s, p, *r['endpoints'].values(), r['focal_minus_rival']['mean'])
