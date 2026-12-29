"""Optimize schedule-only controls without revealing regime or tape to a policy."""
import argparse
from fractions import Fraction
import json

from . import model as m

s, require = m.s, m.require
HERE = s.Path(__file__).resolve().parent
POOL = (1,1,1)
WEIGHTS = (POOL,)+tuple((2*i,10-i,10-i) for i in range(11))
NAMES = ('constant','age','age_start')


def policy(key):
    if len(key)==3:
        initial,loss,gain = key
        return dict(age=0,early=loss,late=loss,gain=gain,initial=initial)
    age,early,late,initial = key
    return dict(age=age,early=early,late=late,gain=0,initial=initial)


def scaled(h,triplet):
    den = 2*40**(h+1)
    require(all(den%d==0 for n,d in triplet),'denominator')
    return tuple(n*(den//d) for n,d in triplet)


def search(laws):
    best = {}
    counts = {}
    for kind in ('constants','calendar'):
        streams = [getattr(item,kind)() for item in laws.values()]
        for records in zip(*streams,strict=True):
            h,key,_ = records[0]
            require(all(row[0]==h and row[1]==key for row in records),'policy order')
            totals = scaled(h,[rec[2] for rec in records])
            groups = ('constant',) if kind=='constants' else ('age_start',) if key[-1] else ('age','age_start')
            a,b,c = totals
            for name in groups:
                counts[h,name] = counts.get((h,name),0)+1
                for w in (WEIGHTS if h==96 else (POOL,)):
                    score = w[0]*a+w[1]*(b+c)
                    index = h,name,w
                    old = best.get(index)
                    if old is None or score>old[0]:
                        best[index] = (score,1,key,totals)
                    elif score==old[0]:
                        _,count,x,y = old
                        best[index] = (score,count+1,key if key<x else x,totals if key<x else y)
    for h in m.HORIZONS:
        require([counts[h,k] for k in NAMES] == [12**3,144*(h+1),1728*(h+1)],'calendar count')
    return best


def average(values,w):
    return sum(x*c for x,c in zip(values,w,strict=True))/sum(w)


def report():
    laws = {name:m.Values(name) for name in m.LAWS}
    choices = json.loads((s.HERE/'selected.json').read_text())
    choices['retry3'] = dict(initial=0,cells=[[0,3],[0,0]]*2)
    ref = {}
    cache = {}
    for name,p in choices.items():
        tables = {k:v.policy(p['cells']) for k,v in laws.items()}
        for h in m.HORIZONS:
            returns = []
            for regime,v in laws.items():
                direct = m.forward(regime,h,p)
                require(direct==v.value(tables[regime],h,p['initial']),'policy disagreement')
                returns.append(Fraction(*direct))
            ref[h,name] = returns
    best = search(laws)
    results = {}
    for h in m.HORIZONS:
        for w in (WEIGHTS if h==96 else (POOL,)):
            label = str(h) if w==POOL else 'stationary_'+str(w[0]*5)
            comparison = {}
            for name in (*choices,*NAMES):
                extra = {}
                if name in choices:
                    values = ref[h,name]
                else:
                    score,ties,key,totals = best[h,name,w]
                    if (h,key) not in cache:
                        cache[h,key] = [m.forward(r,h,policy(key)) for r in laws]
                    actual = cache[h,key]
                    require(totals==scaled(h,actual),'forward validation')
                    values = [Fraction(*item) for item in actual]
                    require(average(values,w)==Fraction(score,sum(w)*2*40**(h+1)),'score')
                    extra = dict(policy=policy(key),ties=ties)
                base = average(ref[h,'full'],w)
                current = average(values,w)
                comparison[name] = dict(expected=round(float(current),8),
                    full_minus_per_turn=round(float((base-current)/h),9),
                    exact_by_regime=[str(item) for item in values],**extra)
            results[label] = comparison
    fixed = ref[96,'no_bit']
    edge = [x-y for x,y in zip(ref[96,'full'],fixed,strict=True)]
    changing = (edge[1]+edge[2])/2
    root = -changing/(edge[0]-changing) if edge[0]!=changing else None
    return dict(regimes=list(laws),tipping_fraction=str(root),
                tipping_percent=None if root is None else round(float(root)*100,6),
                estimates=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    out = report()
    path = HERE/'results.json'
    if args.record:
        with path.open('x') as stream:
            stream.write(json.dumps(out,indent=2)+'\n')
    require(out==json.loads(path.read_text()),'expectation drift')
    print(out['tipping_percent'])
    for k,data in out['estimates'].items():
        print(k,[round(row['expected'],4) for row in data.values()],data['age_start']['policy'])
