"""Duration queries on the fixed subset of completed panels before the hold."""
from collections import Counter
from fractions import Fraction
import json

if __package__:
    from . import sums as q
else:
    import sums as q

check = q.check
SUBSET = set(q.STUDY)-{'exception','fresh_marks'}
PREFIX = {'blank2048','copy2048','fresh2048','wiring2048'}
P,H = q.duration.P,q.duration.H
B,C,F,LB,LF,XB,XF,WF,RF = q.B,q.C,q.F,q.LB,q.LF,q.XB,q.XF,q.WF,q.RF
CONTRASTS = dict(
    exchange_interaction={XB:1,B:-1,XF:-1,F:1},
    blank_intact_twice={B:2,LB:-1,XB:-1},
    fresh_exchange_four={XF:4,F:-1,LF:-1,WF:-1,RF:-1},
    blank_fresh={B:1,XF:3,LB:-1,LF:-1,WF:-1,RF:-1},
    copy={C:1,q.LC:-1},
    blank_substitution={B:1,LB:-1},
    fresh_substitution={F:1,LF:-1},
)


def extract(panels, founders):
    c = q.a.Cohort(founders)
    work,saved = {},{}
    for k,(p,r) in panels.items():
        if p['founders']!=founders or r['state']!='completed':
            continue
        if founders==2048 and k not in PREFIX:
            continue
        if founders==8192 and k not in SUBSET:
            continue
        c.add(p,r)
        arms = tuple(q.a.v.check_plan(p).values())
        perf = r['performance']
        ticks = perf['logical_world_ticks']
        work[k] = (arms,ticks)
        saved[k] = ticks-perf['physical_world_ticks']
    return c,work,saved


def identify(weights,work):
    """Eliminate rows with each equation's coefficient vector retained."""
    pivots = {}
    for arms,ticks in work.values():
        u = [Fraction(int(k in arms)) for k in q.ARMS]+[Fraction(ticks)]
        for col,row in sorted(pivots.items()):
            u = [a-u[col]*b for a,b in zip(u,row,strict=True)]
        i = next((j for j,x in enumerate(u[:-1]) if x),None)
        if i is not None:
            pivots[i] = [x/u[i] for x in u]
        else:
            check(not u[-1],'contradictory time')
    u = [Fraction(weights.get(k,0)) for k in q.ARMS]+[Fraction()]
    for col,row in sorted(pivots.items()):
        u = [a-u[col]*b for a,b in zip(u,row,strict=True)]
    if any(u[:-1]):
        return None
    check(u[-1].denominator==1,'fractional work')
    return -int(u[-1])


def comparison(weights,c,work):
    check(all(sum(v for k,v in weights.items() if k[0]==mode)==0
              for mode in range(3)),'uncancelled development')
    delta = identify(weights,work)
    if delta is None:
        return None
    survivors = sum(v*c.alive[k] for k,v in weights.items())
    return dict(logical_delta=delta, survivor_delta=survivors,
                failure_count_delta=-survivors, failure_work_delta=delta-H*survivors)


def reuse_bound(arms, saved):
    modes = Counter(k[0] for k in arms)
    check(modes==Counter({0:1,1:1,2:2}) and saved>=0, 'not a fresh-only duplicate')
    return saved


def check_example(c,work,saved,d,totals):
    check(set(totals)==set(q.ARMS), 'missing arm')
    for i,n in c.entry.items():
        check(n*P+c.size-n<=d[i]<=c.size*P, 'development outside horizon')
    for arm,t in totals.items():
        n = c.entry[arm[0]]
        check(type(t) is int and n+(H-1)*c.alive[arm]<=t-d[arm[0]]<=n*H,
              'challenge outside horizon')
    for name,(arms,t) in work.items():
        check(sum(totals[k] for k in arms)==t,'panel changed')
        duplicates = Counter(k[0] for k in arms)
        limit = sum((n-1)*d[i] for i,n in duplicates.items())
        check(0<=saved[name]<=limit, 'infeasible prefix savings')


def generate():
    data = q.a.v.verify()
    c,work,saved = extract(data,8192)
    check(work.keys()==SUBSET,'missing registered panel')
    check(len(set(x for x,_ in q.a.v.keys(c.size)))==c.size,'duplicate developments')
    costs,rank = q.reduce_system(work)
    b,xf = costs[B],costs[XF]
    j = work['cross_blank'][1]-xf-costs[C]
    check(j==work['cross_copy'][1]-costs[q.XC]-xf-b,'other path')
    p = work['blank8192'][1]-b-costs[C]-xf
    a = work['fresh8192'][1]-b-costs[C]-xf
    contrasts = {name:comparison(weights,c,work) for name,weights in CONTRASTS.items()}
    for key,value in dict(exchange_interaction=j-b-xf,blank_intact_twice=2*b-p,
                          fresh_exchange_four=4*xf-a,blank_fresh=b+3*xf-p-a+j).items():
        check(contrasts[key]['logical_delta']==value,'panel arithmetic')
    prefix,previous,_ = extract(data,2048)
    historical = comparison(CONTRASTS['exchange_interaction'],prefix,previous)
    bound = reuse_bound(work['cross_blank'][0],saved['cross_blank'])
    floor = 2*bound+2*c.entry[2]+(H-1)*(c.alive[WF]+c.alive[RF])
    gap = 2*b-2*p+2*j-a+floor
    examples = []
    d = (111400000,111845181,111727910)
    for xb,lf in ((115200000,114000000),(113300000,113500000),(115200000,115500000)):
        fresh = j-xb
        combined = a-fresh-lf
        t = {**costs, XB:xb, LB:p-xb, F:fresh, LF:lf, WF:combined//2, RF:combined-combined//2}
        check_example(c,work,saved,d,t)
        left,right = t[B]-t[LB],t[F]-t[LF]
        check(2*left+right>=gap, 'counterexample to bound')
        examples.append(dict(development=d,blank_gap=left,fresh_gap=right,
                             work={q.a.label(k):v for k,v in t.items()}))
    return dict(subset=sorted(work),rank=rank,contrasts=contrasts,interaction_2048=historical,
                p=p,j=j,a=a,fresh_development_min=bound,withdrawal_sum_min=floor,
                pooled_min=gap,larger_gap_min=(gap+2)//3,illustrations=examples)


if __name__ == '__main__':
    print(json.dumps(generate(),indent=2,sort_keys=True))
