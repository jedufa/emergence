"""Reproductive outcomes over a common number of subsequent recorded births."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import argparse
import json

from . import rebuild as b

check, r = b.check, b.r
HORIZONS = 256,512,1024
OUTCOMES = 'parent','children','carriers','grandchildren'
KEYS = 'matched','pairs','parents','pooled'


def endpoints(i, limit, children, carrier):
    kids = [c for c in children.get(i,()) if c<=i+limit]
    grandchildren = {j for c in kids for j in children.get(c,()) if j<=i+limit}
    return int(bool(kids)),len(kids),sum(carrier[c] for c in kids),len(grandchildren)


def chronological(i, limit, families, carrier):
    kids, grandchildren = set(),set()
    for c in range(i+1,i+limit+1):
        p,q = families[c]
        if p in kids or q in kids:
            grandchildren.add(c)
        if i in (p,q):
            kids.add(c)
    return int(bool(kids)), len(kids), sum(carrier[x] for x in kids), len(grandchildren)


def strata(rows, by):
    groups = defaultdict(lambda: [[],[]])
    for i,record in rows.items():
        check(record['options'] in (1,2,3),'no mixed opportunity')
        groups[record[by]][record['carrier']].append(i)
    return [groups[k] for k in sorted(groups) if all(groups[k])]


def contrast(groups, observed):
    """Standardize controls to the number of carriers in each matched group."""
    if not groups:
        return None
    n = sum(len(a) for _,a in groups)
    result = {}
    for j,key in enumerate(OUTCOMES):
        direct = sum(observed[i][j] for _,a in groups for i in a)
        other = sum(observed[i][j] for c,_ in groups for i in c)
        omitted = []
        weighted = Fraction()
        effects = []
        for c,a in groups:
            weight = Fraction(len(a),len(c))
            estimate = weight*sum(observed[i][j] for i in c)
            weighted += estimate
            effects.append((len(a),sum(observed[i][j] for i in a)-estimate))
        difference = direct-weighted
        if len(groups)>1:
            omitted = [str((difference-e)/(n-k)) for k,e in effects]
        result[key] = dict(total=direct, control_total=other, mean=str(Fraction(direct,n)),
                           zero=sum(observed[i][j]==0 for _,a in groups for i in a),
                           control_zero=sum(observed[i][j]==0 for c,_ in groups for i in c),
                           control_mean=str(weighted/n), difference=str(difference/n),
                           leave_one_out=omitted)
    return result


def generate():
    data = json.loads(r.source.SOURCE.read_bytes())
    pairs,donor = b.f.ancestry(data)
    trace = next(t[:b.TARGET] for i,_,t in r.histories() if i==b.UID)
    first = data['first_child']
    end = first+len(data['donors'])-1
    cutoff = end-max(HORIZONS)
    check(cutoff<b.UID,'selection cutoff')

    @lru_cache(maxsize=None)
    def joint(key):
        out = b.f.sparse(key,trace,b.EDIT)
        check(out==b.f.dense(key,trace,b.EDIT),'response mismatch')
        return b.f.classify(out,b.TARGET,(5,0),False)['joint']

    controller = {i:b.f.pair_key(pair) for i,pair in pairs.items()}
    carrier = {i:joint(pair) for i,pair in controller.items()}
    children = defaultdict(list)
    families = {}
    rows = {}
    stats = Counter()
    for i in range(first,end+1):
        p,q = families[i] = tuple(sorted(donor[2*i+s]//2 for s in (0,1)))
        children[p].append(i)
        children[q].append(i)
        if i>cutoff:
            continue
        parents = tuple(sorted((controller[p],controller[q])))
        n = sum(joint(b.f.pair_key(v)) for v in product(*parents))
        observed = carrier[i]
        check((not observed or n) and (observed or n<4),'impossible donation')
        stats[n,int(observed)] += 1
        if 0<n<4:
            width = len(r.decode(pairs[i]))
            rows[i] = dict(options=n,carrier=int(observed),parents=(p,q),
                           width=width,matched=(parents,width),pairs=parents,pooled=0)
    check(sum(stats.values())==cutoff-first+1,'coverage')
    outcomes = {}
    for h in HORIZONS:
        outcomes[h] = {i:endpoints(i,h,children,carrier) for i in rows}
        check(all(outcomes[h][i]==chronological(i,h,families,carrier) for i in rows),
              'offspring comparison')
    report = dict(seed=data['seed'], first=first,end=end,cutoff=cutoff, births=cutoff-first+1,
                  options={i:[stats[i,0],stats[i,1]] for i in range(5)},
                  plan=r.source.e.digest((b.f.HERE/'DESCENT.md').read_bytes()))
    report['mixed'] = len(rows)
    report['mixed_carriers'] = sum(x['carrier'] for x in rows.values())
    output = {}
    for i,x in rows.items():
        p,q = x['parents']
        output[i] = dict(uid=i, p=p, q=q, width=x['width'], options=x['options'],
                         carrier=x['carrier'])
        for h in HORIZONS:
            output[i].update({k+'_'+str(h):v for k,v in zip(OUTCOMES,outcomes[h][i],strict=True)})
    for by in KEYS:
        sets = strata(rows,by)
        report[by] = dict(strata=len(sets), carriers=sum(len(a) for _,a in sets),
                          controls=sum(len(c) for c,_ in sets),
                          contrasts={h:contrast(sets,outcomes[h]) for h in HORIZONS})
        for i in rows:
            output[i][by] = 0
        for number,(c,a) in enumerate(sets,1):
            for i in c+a:
                output[i][by] = number
    raw = r.source.table(list(output.values()))
    report['records'] = r.source.e.digest(raw)
    return {'births.csv':raw,'descent.json':(json.dumps(report,indent=2,sort_keys=True)+'\n').encode()}


def verify(record=False):
    for name,value in generate().items():
        p = b.f.HERE/name
        if record:
            with p.open('xb') as f:
                f.write(value)
        check(p.read_bytes()==value,'drift '+name)
    print("Both offspring counts agree")


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    verify(cli.parse_args().record)
