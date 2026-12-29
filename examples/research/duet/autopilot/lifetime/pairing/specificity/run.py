"""Enumerate intact parental alternatives on the fixed CPU birth records."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json

from . import replay
from .replay import HERE, p

PANELS = ('band', 'exact', 'endpoint', 'all')


def stratum(r):
    return ((r['age']-1)//64, r['width_a'], r['width_b'], r['width'])


def controls(focal, members, births, flags):
    """Exclude any record whose parent slots include the child or an actual parent."""
    member = members[focal]
    excluded = {focal, births[focal].a, births[focal].b}
    key = stratum(member)
    total = hits = 0
    counts = {name: [0, 0] for name in PANELS}
    for c in births.values():
        if c.a in excluded or c.b in excluded:
            continue
        hit = flags[c.i] or flags[c.j]
        total += 1
        hits += hit
        if c.uid not in members:
            continue
        counts['endpoint'][0] += 1
        counts['endpoint'][1] += hit
        other = members[c.uid]
        if stratum(other) == key:
            counts['band'][0] += 1
            counts['band'][1] += hit
            if other['age'] == member['age']:
                counts['exact'][0] += 1
                counts['exact'][1] += hit
    counts['all'] = [total, hits]
    return counts


def observations(members, births, matches):
    rows = []
    for uid, r in members.items():
        row = dict(uid=uid, age=r['age'], width_a=r['width_a'], width_b=r['width_b'],
                   width=r['width'], pair_diff=r['pair_diff'], actual=int(not r['first_neither']))
        for name, (size, n) in controls(uid, members, births, matches[uid]).items():
            row[name+'_n'] = size
            row[name+'_hits'] = n
        rows.append(row)
    return rows


def summary(rows, panel):
    available = [r for r in rows if r[panel+'_n']]
    n, m = len(rows), len(available)
    actual = sum(r['actual'] for r in available)
    estimate = sum((Fraction(r[panel+'_hits'], r[panel+'_n']) for r in available), Fraction())

    def rounded(value):
        return round(float(value), 7)

    # Missing control fractions are independently bounded by zero and one.
    upper = sum(r['actual'] for r in rows)-estimate
    return dict(members=n, covered=m, actual=actual, controls=sum(r[panel+'_n'] for r in rows),
                control_fraction=rounded(estimate/m) if m else None,
                difference=rounded((actual-estimate)/m) if m else None,
                lower=rounded((upper-(n-m))/n) if n else None, upper=rounded(upper/n) if n else None)


def generate(members, births, keys, matches, table):
    rows = observations(members, births, matches)
    groups = defaultdict(list)
    for r in rows:
        groups[stratum(r)].append(r)
    strata = []
    for (band, a, b, child), group in sorted(groups.items()):
        for panel in PANELS[:2]:
            strata.append(dict(band_start=64*band+1, band_end=64*band+64, width_a=a,
                               width_b=b, width=child, panel=panel, **summary(group, panel)))
    tables = {'matches.csv': table, 'members.csv': p.choices.table(rows),
              'strata.csv': p.choices.table(strata)}
    report = dict(protocol='duet.pairing.specificity.v1', inputs=replay.PINS,
                  keys=len(keys), key_order=p.digest(json.dumps(keys).encode('ascii')),
                  comparisons=len(keys)*len(rows), actual=sum(r['actual'] for r in rows),
                  hashes={k: p.digest(raw) for k, raw in tables.items()},
                  panels={name: summary(rows, name) for name in PANELS})
    for field in ('pair_diff', 'actual'):
        report[field+'_split'] = {
            str(k): {name: summary([r for r in rows if r[field] == k], name) for name in PANELS[:2]}
            for k in (0, 1)}
    tables['results.json'] = (json.dumps(report, sort_keys=True, indent=2)+'\n').encode()
    return tables


def verify(folder=HERE, *, full=False, record=False):
    p.check(not record or full, 'record needs complete choice replay')
    members, births, keys = replay.inventory()
    cached = None
    if not full:
        cached = {int(r['uid']): r['bits']
                  for r in csv.DictReader((folder/'matches.csv').read_text().splitlines())}
        p.check(list(cached) == list(members), 'cache coverage')
    matches, table = replay.calculate(members, births, keys, cached)
    tables = generate(members, births, keys, matches, table)
    for name, body in tables.items():
        if record:
            p.transmission.a.save(folder/name, body)
        p.check((folder/name).read_bytes() == body, 'output drift '+name)
    return json.loads(tables['results.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full', action='store_true', help='recompute every distinct controller comparison')
    cli.add_argument('--record', action='store_true', help='save derived tables if absent')
    args = cli.parse_args()
    print(verify(full=args.full, record=args.record)['panels'])
