"""Recalculate the eight comparisons by integer products and a fair-coin recursion."""
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'


def rows(name):
    with (DATA/name).open(newline='') as f:
        return list(csv.DictReader(f))


def exact(w,l):
    # Every step adds a fair coin. Retain the two symmetric tails.
    mass = [1]
    for _ in range(w+l):
        mass = [a+b for a,b in zip([0]+mass,mass+[0],strict=True)]
    return Fraction(sum(v for i,v in enumerate(mass) if abs(2*i-w-l)>=abs(w-l)),sum(mass))


def ratio(row,name):
    if name=='depth':
        return row['deep'],max(1,row['active'])
    if name in ('response','partial'):
        return (row['changes'] if row['active'] or name=='partial' else 0),max(1,row['probes'])
    return int(row[name+'_active']>0),1


def compare(test,cohort):
    first,second,metric = (test[k] for k in ('first','second','metric'))
    delta = []
    for group in cohort:
        a,b = ratio(group[first],metric)
        c,d = ratio(group['copy'],second[5:]) if second.startswith('copy_') else ratio(group[second],metric)
        delta.append(Fraction(a*d-b*c,b*d))
    w,l = sum(x>0 for x in delta),sum(x<0 for x in delta)
    p = exact(w,l)
    results = dict(wins=w,losses=l,ties=512-w-l,passed=int(w>l and 160*p<1))
    for k,v in results.items():
        if int(test[k])!=v:
            raise ValueError((first,second,metric,k))
    for k,v in [('p',p),('adjusted',min(1,p*8)),('mean_difference',sum(delta)/512)]:
        if abs(float(test[k])-float(v))>1.e-14:
            raise ValueError((first,second,metric,k))


def main():
    panel = rows('panel.csv')
    if len(panel)!=1536:
        raise ValueError('incomplete panel')
    cohort = []
    arms = ('blank','copy','random')
    for i in range(512):
        group = {}
        for j,k in enumerate(arms):
            row = panel[i*3+j]
            if (int(row['seed']),int(row['mode']))!=(3950000034+16249*i,j):
                raise ValueError('wrong assignment')
            group[k] = {key:int(v) for key,v in row.items() if not key.endswith('_sha256')}
        cohort.append(group)
    tests = rows('tests.csv')+rows('partial.csv')
    if len(tests)!=10:
        raise ValueError('test count')
    for test in tests:
        compare(test,cohort)
    print('Verified eight primary and two supplementary calculations.')
    for label in ('active','normal_active','third_active','remove_active'):
        print(label,sorted(Counter(''.join(str(int(g[k][label]>0)) for k in arms)
                                   for g in cohort).items()))
    for arm in arms:
        group = [g[arm] for g in cohort]
        print(arm,'lost with probes / changes',*[sum(not r['active'] and r[k]>0 for r in group)
                                               for k in ('probes','changes')])
        print(arm,'simulated ticks',sum(sum(r[k] for k in ('ticks','normal_ticks','third_ticks','remove_ticks'))
                                         for r in group))
        print(arm,'entrants with a marked withdrawal affecting terminal bytes',
              sum(r['mode']==str(arms.index(arm)) and int(r['marks'])>0 and
                  r['normal_sha256']!=r['remove_sha256'] for r in panel))


if __name__=='__main__':
    main()
