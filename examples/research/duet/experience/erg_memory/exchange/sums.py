"""Cross-check additive ERG totals and isolate within-growth contrasts."""
from fractions import Fraction
from itertools import combinations
import json

if __package__:
    from . import stability as s
    from .. import duration
else:
    import stability as s
    import duration

a, check = s.a, s.check
B,C,F = s.RULES
XB,XC,XF = (s.X[z] for z in s.RULES)
LB,LC,LF = ((i,0,4) for i in range(3))
WC,RC,WF,RF = ((i,0,t) for i in (1,2) for t in (1,2))
ARMS = tuple(sorted(s.SIX+(LB,LC,LF,WC,RC,WF,RF)))
STUDY = {
    'copy8192': (C,LC,WC,RC,XC), 'intact_lag':(C,LC),
    'mark_intact': (WC,C), 'mark_lag':(WC,LC), 'row_lag':(RC,LC),
    'fresh8192':(F,LF,WF,RF,XF,C,B), 'blank8192': (B,LB,XB,C,XF),
    'cross_copy':(XC,XB,XF,B,F), 'cross_blank':(XB,XF,F,C),
    'cross_fresh':(XF,C), 'exception':(LB,XB,C,F,XC,XF), 'fresh_marks':(WF,RF)
}


def reduce_system(work):
    """Eliminate exact rows. Infer no absolute value from a free variable."""
    matrix = [[Fraction(int(arm in arms)) for arm in ARMS]+[Fraction(total)]
              for arms,total in work.values()]
    rank = 0
    for j in range(len(ARMS)):
        k = next((i for i in range(rank,len(matrix)) if matrix[i][j]),None)
        if k is None:
            continue
        matrix[rank],matrix[k] = matrix[k],matrix[rank]
        pivot = matrix[rank] = [x/matrix[rank][j] for x in matrix[rank]]
        for k,r in enumerate(matrix):
            if k!=rank and r[j]:
                matrix[k] = [x-r[j]*y for x,y in zip(r,pivot,strict=True)]
        rank += 1
    totals = {}
    for row in matrix:
        idx = [j for j,x in enumerate(row[:-1]) if x]
        check(idx or row[-1]==0, 'inconsistent sum')
        if len(idx)==1:
            check(row[-1].denominator==1 and row[-1]>=0, 'invalid integer work')
            totals[ARMS[idx[0]]] = int(row[-1])
    return totals,rank


def subtract(work):
    """Apply the registered subtractions only when every required panel is present."""
    if not set(STUDY)-{'fresh_marks'} <= work.keys():
        return {}
    values = {k:v for k,(_,v) in work.items()}
    for k in set(STUDY) & work.keys():
        check(set(work[k][0])==set(STUDY[k]),'wrong panel')
    copy = duration.solve({k:values[k] for k in duration.DESIGNS if k in values})
    totals = {duration.CODES[k]:v for k,v in copy.items()}
    c,xc = totals[C],totals[XC]
    xf = values['cross_fresh']-c
    xb_f = values['cross_blank']-xf-c
    b = values['cross_copy']-xc-xf-xb_f
    lb_xb = values['blank8192']-b-c-xf
    lb = values['exception']-c-xc-xf-xb_f
    xb = lb_xb-lb
    f = xb_f-xb
    totals.update({B:b,LB:lb,XB:xb,XF:xf,F:f})
    if 'fresh_marks' in values:
        totals[LF] = values['fresh8192']-values['fresh_marks']-b-c-f-xf
    return totals


def development(c, work, totals):
    """Check all measured singleton sums and identifiable same-growth group sums."""
    out = {}
    for i,rule in enumerate(s.RULES):
        entrants = c.entry[i]
        n, prefix, horizon = c.size, duration.P, duration.H
        low,high = entrants*prefix+n-entrants,n*prefix
        tests = [((a,),t) for a,t in totals.items() if a[0]==i]
        for arms,total in work.values():
            group = [k for k in arms if k[0]==i]
            other = [k for k in arms if k[0]!=i]
            if group and all(k in totals for k in other):
                tests.append((group,total-sum(totals[k] for k in other)))
        for arms,total in tests:
            narm = len(arms)
            minimum = sum(entrants+c.alive[x]*(horizon-1) for x in arms)
            low = max(low,(total+narm-1)//narm-entrants*horizon)
            high = min(high,(total-minimum)//narm)
        check(low<=high,'infeasible development interval')
        out[a.label(rule)] = [low,high]
    return out


def marks(c):
    if c.intersection(WF,RF) is None:
        return None
    ordinary,all_marks,third = (c.alive[x] for x in (F,WF,RF))
    aw,ar,wr = (c.intersection(i,j) for i,j in combinations((F,WF,RF),2))
    bounds = a.joint_bounds(c.size,ordinary,all_marks,third,aw,ar,wr)
    low,high = bounds['all_three']
    return dict(paired=c.pair(WF,RF),all_three=[low,high],
                intact_and_all_without_row3=[aw-high,aw-low],
                intact_and_row3_without_all=[ar-high,ar-low],
                either_removal_but_not_intact=[all_marks+third-wr-aw-ar+low,
                                               all_marks+third-wr-aw-ar+high])


def exception(c):
    if c.alive[LB]!=1 or any(c.intersection(LB,t) is None for t in s.SIX):
        return None
    return {a.label(t):c.intersection(LB,t) for t in s.SIX}


def report(panels=None):
    if panels is None:
        panels = a.v.verify()
    c = s.load(panels)
    s.measure(c,a.key_check(0,c.size)['touched'])
    work = {}
    for stem,(plan,record) in panels.items():
        if plan['founders']!=c.size or record['state']!='completed':
            continue
        arms = tuple(a.v.check_plan(plan).values())
        if stem in STUDY:
            check(set(STUDY[stem])==set(arms),'changed duration assignment')
        work[stem] = (arms,record['performance']['logical_world_ticks'])
    totals, rank = reduce_system(work)
    separate = subtract(work)
    if separate:
        check(all(totals.get(k)==v for k,v in separate.items()),'inconsistent subtractions')
    contrasts = {}
    for i,rule in enumerate(s.RULES):
        for left,right in ((rule,(i,0,4)),(s.X[rule],(i,0,4)),(rule,s.X[rule])):
            if not (left in totals and right in totals):
                continue
            t = c.pair(left,right)
            flips = None if t is None else (t['losses'],t['gains'])
            contrasts[s.label(left,right)] = duration.contrast(
                totals[left]-totals[right],c.entry[i],c.alive[left],c.alive[right],flips,c.size)
    return dict(panels=sorted(work),rank=rank,identified={a.label(k):v for k,v in totals.items()},
                unobserved_panels=sorted(set(STUDY)-work.keys()),
                separate_checks=len(separate),
                development=development(c,work,totals), contrasts=contrasts,
                exception=exception(c),fresh_removal=marks(c))


if __name__ == '__main__':
    print(json.dumps(report(),indent=2,sort_keys=True))
