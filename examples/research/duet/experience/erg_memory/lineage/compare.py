"""Audit matched flips, signed concordance and survival under all three tests."""
from itertools import combinations
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if __package__:
    from . import timing as t
    from .certificates import bounds as b
else:
    sys.path.insert(0,str(HERE.parents[1]))
    from erg_memory.lineage import timing as t
    from erg_memory.lineage.certificates import bounds as b

check=t.check
arms=t.RULES


def predicate(lower,upper,threshold=0):
    check(lower<=upper,'reversed interval')
    return 'yes' if lower>threshold else 'no' if upper<=threshold else 'open'


def overlap(u,v,uv):
    twice=u+v-uv
    check(twice%2==0 and 0<=twice<=2*min(u,v),'invalid flip distances')
    n=twice//2
    return dict(first=u,second=v,both=n,first_only=u-n,second_only=v-n,union=u+v-n)


def paired(c):
    b.observed(c)
    results={}
    for x,y in b.PAIRS:
        p=c.pair(arms[x],arms[y])
        check(p is not None,'missing pair')
        results[x+'-'+y]=p
    for triple in combinations(b.CODES,3):
        selections=[arms[z] for z in triple]
        common={x[0] for x in selections}
        ceiling=c.entry[common.pop()] if len(common)==1 else c.size
        t.a.joint_bounds(ceiling,*(c.alive[j] for j in selections),
                         *(c.intersection(j,k) for j,k in combinations(selections,2)))
    return results


def distance(c,x,y):
    return t.s.flips(c.pair(arms[x],arms[y]))


def within(c,rule,left,right):
    x,y=left+rule,right+rule
    info=overlap(distance(c,rule,x),distance(c,rule,y),distance(c,x,y))
    targets=[arms[a] for a in (rule,x,y)]
    limits=t.a.joint_bounds(c.entry[arms[rule][0]],*(c.alive[j] for j in targets),
                            *(c.intersection(j,k) for j,k in combinations(targets,2)))
    losses=limits['blank_only']
    gains=limits['copy_fresh_only']
    check(all(losses[i]+gains[1-i]==info['both'] for i in [0,1]),'loss and gain exhaustion')
    info.update(losses_outer=losses,gains_outer=gains)
    n=info['second']
    test=2*info['both']>n if right=='R' else 2*info['both']<n
    info['prediction']='open' if not n else 'yes' if test else 'no'
    return info


def signed(c,tag):
    def joint(x,y):
        return c.intersection(arms[x],arms[y])
    left,right=tag+'C',tag+'F'
    return joint('C','F')-joint('C',right)-joint(left,'F')+joint(left,right)


def compare(c,limits):
    records=paired(c)
    results={}
    for rule in 'CF':
        for u,v in combinations('WRX',2):
            key=rule+'_'+u+v
            data=within(c,rule,u,v)
            for sign in ('losses','gains'):
                bound=limits[key+'_'+sign]['bounds']
                lo,hi=data[sign+'_outer']
                check(lo<=bound[0]<=bound[1]<=hi,'inconsistent direction')
                data[sign]=bound
            results[key]=data
    cross={}
    for tag in 'WRX':
        value=signed(c,tag)
        check(limits[tag+'_signed']['bounds']==[value,value],'different signed overlap')
        kinds=('same','opposite','both','losses','gains','C_loses_F_gains','C_gains_F_loses')
        cross[tag]={name:limits[tag+'_'+name]['bounds'] for name in kinds}
        cross[tag]['signed']=value
        cross[tag]['prediction']=predicate(value,value) if tag!='X' else 'reference'
    counts={k:v['bounds'] for k,v in limits.items() if k.startswith('robust_') or
            k.endswith('without_WR') or k in ('all_ten','any_success')}
    for rule,other in [('C','F'),('F','C')]:
        only=c.pair(arms[rule],arms[other])['losses']
        check(0<=counts['robust_'+rule][0]<=counts['robust_'+rule][1]<=only,'impossible robust count')
    n=records['C-F']['losses']
    return dict(origins=c.size,copy_only=n,paired=records,within=results,across=cross,counts=counts,
                all_sharp=all(x['sharp'] for x in limits.values()),
                more_copy=predicate(*counts['robust_C_minus_F']),
                majority_copy=predicate(*counts['robust_C'],threshold=n//2) if n else 'open')


def report():
    data=t.a.v.verify()
    t.interruption(data)
    c=t.s.load(data)
    x=b.saved(b.observed(c))
    return compare(c,x)


if __name__=='__main__':
    print(json.dumps(report(),indent=2,sort_keys=True))
