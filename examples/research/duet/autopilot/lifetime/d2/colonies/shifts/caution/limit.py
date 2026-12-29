"""Stationary idealization. A renewal calculation checked by a finite-state chain."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json

from .panel import RATES, require

H=F(1,5)
POLICIES=('switch','pending','parity')


def components(t,r,h):
    """Odd and even gap powers, and counterparts conditioning on a final gap."""
    a=2-t*(1-h)
    denominator=a*a-(t*h)**2*r
    odd=2*t*h/denominator
    even=2*a/denominator-1
    return odd,even,t*a/denominator,t*t*h*r/denominator


def renewal(p,q,h=H):
    t,r=1-2*p,1-2*q
    odd,even,last_odd,last_even=components(t,r,h)
    zero_noise=components(t,0,h)[1]
    zero_total=components(1,0,h)[1]
    carry={'switch':even,'pending':even+zero_total-zero_noise,
           'parity':components(1,r*r,h)[1]}
    results={}
    for policy,b in carry.items():
        u=odd/(1-b)
        match=even+r*u*odd
        first=last_even+r*u*last_odd
        results[policy]=dict(signed=(1+match)/2,returns=(1+first)/2,
                             energy=(4*match-F(3,2)-h)/(1+h),mode=(1+u)/2)
    return results


def row(policy, state, truth, rule, p, q, h):
    """One signed offer and optional gap. Track the next relative error."""
    x,y,b=state
    pred=truth if x else -truth
    reverse=rule if y else not rule
    out=defaultdict(F)
    resumed=energy=correct=good_mode=F(0)
    for cue in (-1,1):
        eat=cue==pred
        pays=cue==truth
        sign,m,flag=pred,reverse,b
        if eat:
            sign=cue if pays else -cue
            if not pays and (policy=='switch' or flag):
                m=not m
            flag=False
            good_mode+=int(m==rule)
        correct+=F(eat==pays,2)
        energy+=F(-1-eat+eat*(8 if pays else -8),2)
        for gap,change,toss in ((False,False,1-h),(True,False,h*(1-q)),(True,True,h*q)):
            new_rule=rule^change
            next_food=-truth if gap and new_rule else truth
            next_pred=-sign if gap and m else sign
            next_flag=flag
            if gap and policy!='switch':
                next_flag=(policy=='pending' or not flag)
            for disturbed,w in ((False,1-p),(True,p)):
                new_food=-next_food if disturbed else next_food
                destination=(new_food==next_pred,new_rule==m,next_flag)
                probability=toss*w/2
                out[destination]+=probability
                resumed+=probability*gap*destination[0]
    require(sum(out.values())==1,'stochastic matrix')
    return out,dict(signed=correct,returns=resumed/h,energy=(energy-h)/(1+h),mode=good_mode)


def solve(rows):
    """Solve balance by exact elimination with an independent normalization."""
    n=len(rows)
    matrix=[[rows[i][0][j]-F(i==j) for i in rows]+[F(0)] for j in rows]
    matrix[-1]=[F(1)]*(n+1)
    for j in range(n):
        k=next(i for i in range(j,n) if matrix[i][j])
        matrix[j],matrix[k]=matrix[k],matrix[j]
        matrix[j]=[x/matrix[j][j] for x in matrix[j]]
        for k in range(n):
            if k!=j:
                matrix[k]=[x-matrix[k][j]*y for x,y in zip(matrix[k],matrix[j],strict=True)]
    weights={s:r[-1] for s,r in zip(rows,matrix,strict=True)}
    require(sum(weights.values())==1 and min(weights.values())>=0,'stationary measure')
    for j in rows:
        require(sum(weights[i]*rows[i][0][j] for i in rows)==weights[j],'balance failure')
    return {f:sum(weights[s]*rows[s][1][f] for s in rows)
            for f in ('signed','returns','energy','mode')}


def direct(policy,p,q,h=H):
    flags=(False,) if policy=='switch' else (False,True)
    transitions={}
    for key in product((False,True),(False,True),flags):
        # Check that all four absolute sign and rule labels lump exactly.
        options=[row(policy,key,truth,m,p,q,h) for truth in (-1,1) for m in (False,True)]
        require(all(other==options[0] for other in options[1:]),'lumping failed')
        transitions[key]=options[0]
    return solve(transitions)


def check(p,q,h=H):
    closed=renewal(p,q,h)
    for policy in POLICIES:
        require(closed[policy]==direct(policy,p,q,h),'stationary disagreement')
    return closed


def report():
    result={}
    for p,q in RATES:
        values=check(F(p,32),F(q,16))
        fee=values['pending']['energy']-values['switch']['energy']
        result[f'p{p}_q{q}']={**values,'break_even':fee}
    return result


if __name__=='__main__':
    print(json.dumps(report(),default=str,sort_keys=True,indent=2))
