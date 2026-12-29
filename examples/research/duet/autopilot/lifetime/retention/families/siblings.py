"""Standardize two control definitions to the same set of carriers."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
from . import descent as d

check = d.check
HERE = d.b.f.HERE


def means(values):
    return sum(values,Fraction())/len(values)


def compare(rows, original):
    equal = {}
    for i,x in rows.items():
        equal[i] = dict(x,siblings=(x['p'],x['q'],x['width']))
    groups = d.strata(equal,'siblings')
    members = [i for _,a in groups for i in a]
    report = dict(groups=len(groups), carriers=len(members),
                  controls=sum(len(c) for c,_ in groups), members=members)
    if not members:
        return report
    report['horizons'] = {}
    for h in d.HORIZONS:
        observed = {i:tuple(x[k+'_'+str(h)] for k in d.OUTCOMES)
                    for i,x in rows.items()}
        result = d.contrast(groups,observed)
        report['horizons'][h] = result
        if h!=1024:
            continue
        direct = Fraction(result['parent']['difference'])
        table = {}
        for by in ('matched','parents'):
            strata = defaultdict(list)
            for i,x in rows.items():
                if x[by] and not x['carrier']:
                    strata[x[by]].append(observed[i][0])
            deltas = {}
            for i in members:
                key = rows[i][by]
                check(key and key in strata, 'carrier lost')
                deltas[i] = observed[i][0]-means(strata[key])
            middle = means(list(deltas.values()))
            initial = Fraction(original[by]['contrasts']['1024']['parent']['difference'])
            selection = middle-initial
            controls = direct-middle
            check(initial+selection+controls==direct,'path identity')
            table[by] = dict(start=str(initial), restricted=str(middle),
                             membership_shift=str(selection), control_shift=str(controls),
                             final=str(direct))
        # Count once per eligible carrier, finding siblings directly without group IDs.
        own = []
        for i in members:
            candidates = [observed[j][0] for j,x in equal.items() if not x['carrier']
                          and x['siblings']==equal[i]['siblings']]
            own.append(observed[i][0]-means(candidates))
        check(means(own)==direct,'sibling comparison')
        report['paths'] = table
    return report


def generate():
    data = (HERE/'births.csv').read_bytes()
    original = json.loads((HERE/'descent.json').read_bytes())
    check(d.r.source.e.digest(data)==original['records'],'changed inputs')
    rows = {int(x['uid']):{k:int(v) for k,v in x.items()}
            for x in csv.DictReader(data.decode().splitlines())}
    check(len(rows)==original['mixed'],'coverage')
    report = compare(rows,original)
    report.update(plan=d.r.source.e.digest((HERE/'SIBLINGS.md').read_bytes()),
                  inputs=original['records'])
    return report


def verify(record=False):
    data = generate()
    body = (json.dumps(data,sort_keys=True,indent=2)+'\n').encode()
    file = HERE/'siblings.json'
    if record:
        with file.open('xb') as f:
            f.write(body)
    check(body==file.read_bytes(),'sibling drift')
    print(data['groups'],data['carriers'],data['controls'])
    for h,row in data.get('horizons',{}).items():
        x = row['parent']
        print(h,x['total'],x['control_total'],*(round(100*float(Fraction(x[k])),4)
              for k in ('mean','control_mean','difference')),
              [round(100*float(f(map(Fraction,x['leave_one_out']))),4) for f in (min,max)]
              if x['leave_one_out'] else None)
    for k,row in data.get('paths',{}).items():
        print(k,{x:round(100*float(Fraction(y)),4) for x,y in row.items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    verify(cli.parse_args().record)
