"""Exact stationary predictions in an auxiliary model without death or birth."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product

from .rules import action, advance, check, preferred, start

HALF = F(1,2)
H = F(1,5)
Q = (F(0), F(1,16), HALF)
P = (F(0), F(1,32))


def closed(rule, q, p=0, h=H):
    """Solve the closed equations for two error correlations."""
    check(rule in ('hold','reverse','switch'), 'no closed form registered')
    q,p,h = F(q),F(p),F(h)
    check(0<h<1 and 0<=p<=HALF and 0<=q<=HALF,'rates')
    t,r = 1-2*p, 1-2*q
    # Conditional correlation between sign and mode errors after the signed action.
    keep = F(1) if rule=='switch' else HALF
    ratio = keep*t*h/(1-keep*t*(1-h))
    hit = 1/(2-t*((1-h)+h*r*ratio))
    return dict(signed=hit, resumption=(1+t*r*ratio*hit)/2,
                other=(1+t*hit)/2, net_per_tick=(8*hit-F(11,2)-h)/(1+h))


def coin(x):
    return [(v, a) for v,a in ((0,1-x),(1,x)) if a]


def relative(state, sign, mode):
    return (int(preferred(state)!=sign), mode ^ (state>>1 & 1), state>>2)


def branch(rule, state, sign, mode, q, p, h):
    """Use actual control transitions. Collapse only after applying all events."""
    transitions = defaultdict(F)
    for cue, gap in product((-1,1), (0,1)):
        meal = action(state, cue)
        child = advance(rule, state, cue, meal and cue==sign)
        if gap:
            child = advance(rule, child, 0, False)
        for flip, w in coin(q if gap else F(0)):
            next_mode = mode ^ flip
            for other, v in coin(p):
                next_sign = -sign if other ^ (gap & next_mode) else sign
                end = relative(child, next_sign, next_mode)
                transitions[gap, end] += HALF*(h if gap else 1-h)*w*v
    return dict(transitions)


def matrix(rule, q, p, h):
    """Verify closure of the error representation over all sign and mode labels."""
    check(rule in ('hold','reverse','switch','odd'), 'single blank required')
    if rule in ('hold','reverse'):
        states = (start(rule),start(rule)+1)
    else:
        states = range(4 if rule=='switch' else 8)
    rows = {}
    for state,sign,mode in product(states,(-1,1),(0,1)):
        key = relative(state,sign,mode)
        row = branch(rule,state,sign,mode,q,p,h)
        check(sum(row.values())==1 and rows.setdefault(key,row)==row,'non-Markov projection')
    return rows


def solve(system, n):
    """Exact elimination including the redundant normalization check."""
    i = 0
    for j in range(n):
        k = next((k for k in range(i,len(system)) if system[k][j]),None)
        check(k is not None, 'incompletely specified stationary distribution')
        system[i],system[k] = system[k],system[i]
        system[i] = [v/system[i][j] for v in system[i]]
        for k,r in enumerate(system):
            if k!=i and r[j]:
                system[k] = [a-r[j]*b for a,b in zip(r,system[i],strict=True)]
        i+=1
    check(not any(any(row) for row in system[n:]),'inconsistent equations')
    return [row[-1] for row in system[:n]]


def stationary(rule, q, p=0, h=H):
    """Stationary solution of the joint relative-error chain before a signed offer."""
    q,p,h = F(q),F(p),F(h)
    check(0<h<1 and 0<=p<=HALF and 0<=q<=HALF,'rates')
    rows = matrix(rule,q,p,h)
    keys = sorted(rows)
    check(all(dest in rows for row in rows.values() for _,dest in row),'unrepresented state')
    n=len(keys)
    equations = []
    for end in keys:
        col = [sum(rows[src].get((gap,end),F(0)) for gap in (0,1)) - (src==end) for src in keys]
        equations.append(col+[F(0)])
    equations.append([F(1)]*(n+1))
    if not q and rule in ('hold','reverse'):
        # With a fixed world and fixed inherited belief the mismatch
        # classes never mix. Start with a fair private rule at birth.
        equations.append([F(d) for _,d,_ in keys]+[HALF])
    probability = dict(zip(keys,solve(equations,n),strict=True))
    check(sum(probability.values())==1 and min(probability.values())>=0,'stationary weights')
    hit = [F(0),F(0)]
    net = F(0)
    for src,w in probability.items():
        for (gap,end),mass in rows[src].items():
            if not end[0]:
                hit[gap]+=w*mass
        # Rest and harvest have probability 1/2 each on a signed step.
        # Count blank upkeep separately. No demographic replacement.
        net += w*(HALF*(-1 + (-2 + (-8 if src[0] else 8))) - h)
    check(sum(hit)==sum(w for st,w in probability.items() if not st[0]),'conservation')
    return dict(signed=sum(hit),resumption=hit[1]/h,other=hit[0]/(1-h),net_per_tick=net/(1+h))


def summary():
    results=[]
    for p,q in product(P,Q):
        row = dict(p=str(p),q=str(q),h=str(H))
        for rule in ('hold','reverse','switch','odd'):
            ans=stationary(rule,q,p)
            if rule!='odd':
                check(ans==closed(rule,q,p),'closed form disagreement')
            if q==HALF:
                check(ans['resumption']==HALF,'information leaked')
            row[rule] = {k:str(v) for k,v in ans.items()}
        check(row['hold']==row['reverse'],'failed sign symmetry')
        results.append(row)
    return results
