"""Parent-level contrasts. Dependent copies are averaged within a founder."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import comb
from statistics import median

from . import audit, garden, run as r


def differences(values):
    plus = sum(x > 0 for x in values)
    minus = sum(x < 0 for x in values)
    n = plus+minus
    p = min(1., 2*sum(comb(n,k) for k in range(min(plus,minus)+1))/2**n)
    return dict(higher=plus, lower=minus, tied=len(values)-n, mean=float(sum(values)/len(values)),
                unadjusted_sign_p=p)


def moving(parent):
    records = audit.rows(parent/'challenge/challenges.csv')
    groups = defaultdict(list)
    by_key = {(x['seed'], x['arm'], x['trial']): x for x in records}
    for x in records:
        if x['trial'] in ('ordered', 'permuted'):
            y = by_key[x['seed'], x['arm'], x['trial']+'_latest']
            groups[x['seed']].append((int(int(x['active'])>0)-int(int(y['active'])>0),
                                      int(x['ticks'])-int(y['ticks'])))
    def delta(j):
        return differences([Fraction(sum(p[j] for p in group), len(group)) for group in groups.values()])
    return dict(origins=len(groups), exposures=sum(map(len,groups.values())),
                intact_minus_latest=delta(0), ticks_difference=delta(1),
                median_risk={k: median(int(x['risk'])/int(x['decisions']) for x in records
                            if x['trial']==k and x['arm'] in ('hidden','combined'))
                            for k in ('sham','ordered','permuted')})


def upbringing(parent):
    rows = audit.rows(parent/'histories/histories.csv')
    result = {}
    for h in garden.HISTORIES:
        record = {}
        for test in garden.TESTS.values():
            xs = [x for x in rows if x['history']==h and x['test']==test and x['status']=='observed']
            record[test] = {k: median(int(x[k]) for x in xs) for k in ('active','ticks','births','earned','lost')}
            record[test]['median_risk'] = median(int(x['risk'])/int(x['decisions']) for x in xs)
        result[h] = record
    return result


def inherited(parent):
    folder = parent/'garden'
    receipt = json.loads((folder/'receipt.json').read_text())
    r.require(receipt['parent'] == r.digest(parent/'histories/histories.csv')
              and receipt['design'] == r.digest(r.HERE/'GARDEN.md')
              and receipt['sha256'] == r.digest(folder/'garden.csv')
              and receipt['founders'] == r.digest(folder/'founders.csv'), 'garden provenance')
    counts = audit.rows(folder/'founders.csv')
    rows = audit.rows(folder/'garden.csv')
    entries = [x for x in audit.rows(parent/'histories/histories.csv')
               if x['test']=='development' and int(x['active'])]
    r.require(len(rows)==192*len(entries) and sum(int(x['ticks']) for x in rows)==receipt['decisions']
              and len(receipt['native'])==len(entries), 'garden totals')
    snapshots, fields = [], {}
    for i, e in enumerate(entries):
        batch = rows[i*192:(i+1)*192]
        expected = [(rank, j, name, mode) for rank in range(8) for j in range(4)
                    for name in ('return','front','remap') for mode in garden.MODES]
        roster = {}
        for x, key in zip(batch,expected,strict=True):
            for k in x:
                if k not in ('seed','field','history','test','mode'):
                    x[k] = int(x[k])
            r.require((x['rank'],x['fixture'],x['test'],x['mode'])==key
                      and all(x[k]==e[k] for k in ('seed','history','field')), 'garden pairing')
            r.require(fields.setdefault((x['seed'],x['fixture']),x['site']) == x['site'] and
                      roster.setdefault(x['rank'],x['uid'])==x['uid'], 'garden identity')
            r.require(x['energy']==30+x['earned']-x['lost']-x['paid']-x['travel']-x['attack_attempts']
                      -x['gathers'] and x['net']==x['energy']-30 and x['alive'] in (0,1)
                      and x['living_energy']==x['alive']*x['energy'] and (not x['alive'] or x['ticks']==192),
                      'garden balance')
        r.require(len(set(roster.values()))==8, 'reused subject')
        snapshots.extend(garden.summarize(batch, mode) for mode in garden.MODES)
    r.require([{k:str(v) for k,v in x.items()} for x in snapshots] == counts, 'garden summaries')
    result = {}
    for mode in garden.MODES:
        control = [x for x in snapshots if x['mode']==mode and x['history']=='fixed']
        summary = {}
        for h in garden.HISTORIES:
            group = [x for x in snapshots if x['mode']==mode and x['history']==h]
            r.require([x['seed'] for x in group]==[x['seed'] for x in control], 'garden founders')
            trial = {k:sum(x[k] for x in group) for k in group[0] if k not in ('seed','field','history','mode')}
            trial['origins'] = len(group)
            # All three tests must be passed by the same sampled carrier at the same site.
            cases = defaultdict(list)
            for x in rows:
                if x['history']==h and x['mode']==mode:
                    cases[x['seed'], x['rank'], x['site']].append(x)
            r.require(all(len(v)==3 for v in cases.values()) and len(cases)==32*len(group), 'triples')
            for name, threshold in [('alive', 0), ('gained', 30)]:
                winners = [k for k, v in cases.items() if min(x['living_energy'] for x in v)>threshold]
                r.require(len(winners)==trial[name+'_all'], 'three-test accounting')
                trial[name+'_without_moves'] = sum(not any(x['moves'] for x in cases[k]) for k in winners)
                trial[name+'_origins'] = len({k[0] for k in winners})
                trial[name+'_subjects'] = len({k[:2] for k in winners})
                trial[name+'_multiple_sites'] = sum(
                    count>1 for count in Counter(k[:2] for k in winners).values())
            if h != 'fixed':
                trial['vs_fixed'] = {k:differences([x[k]-c[k] for x,c in zip(group,control,strict=True)])
                                     for k in ('alive_all','gained_all','living_energy')}
            summary[h] = trial
        result[mode] = summary
    return result


def compare(parent):
    return dict(moving=moving(parent), history_medians=upbringing(parent), garden=inherited(parent))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cohort', choices=r.COHORTS)
    print(json.dumps(compare(r.HERE/'data'/cli.parse_args().cohort), indent=2))
