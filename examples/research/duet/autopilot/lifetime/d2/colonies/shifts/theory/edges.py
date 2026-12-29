"""Stationary comparison under all completions of two unobserved harmful transitions."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product

from . import exact, rates
from .rules import check, action, preferred

KEYS = tuple(product(range(4), (-1, 1), (0, 1)))
FULL = (2, 0)
HALF = F(1, 2)


def table(one, three):
    # Labels in order S-, S+, R-, R+. Destinations after a harmful gather.
    return exact.encode(range(4), (3, one, 1, three))


def row(genome, key, q, p, h):
    """16 physical states. No assumed symmetry of the two harmful transitions."""
    i, sign, mode = key
    result = defaultdict(F)
    for cue in (-1, 1):
        took = action(i, cue)
        rose = int(took and cue == sign)
        j = exact.destination(genome, i, cue, rose)
        for gap, prob in rates.coin(h):
            k = exact.destination(genome, j, 0, False) if gap else j
            for change, u in rates.coin(q if gap else F(0)):
                new = mode ^ change
                for extra, v in rates.coin(p):
                    end = -sign if extra ^ (gap and new) else sign
                    result[gap,k,end,new] += HALF*prob*u*v
    check(sum(result.values())==1,'transition balance')
    return result


def backcheck(pair, weights, q, p, h, totals):
    """Independently pull each destination's mass back to its possible predecessors.

    No packed code, controller functions or forward transition matrix here.
    At a mismatch, half the mass rests and half takes a harmful meal.
    """
    wrong = (3, pair[0], 1, pair[1])
    post = defaultdict(F)
    for (i,s,m), x in weights.items():
        post[i,s,m] += HALF*x
        target = i if (i%2 == (s==1)) else wrong[i]
        post[target,s,m] += HALF*x
    correct, after_gap = F(0), F(0)
    for (i,s,m), x in weights.items():
        same, changed = F(0), F(0)
        for t,v in ((s,1-p),(-s,p)):
            same += v*post[i,t,m]
            # Invert the blank step using the final true and estimated modes.
            prior = i if i<2 else i ^ 1
            r = -t if m else t
            changed += v*((1-q)*post[prior,r,m]+q*post[prior,r,1-m])
        check(x==(1-h)*same+h*changed,'reverse balance')
        if i%2 == (s==1):
            correct += x
            after_gap += changed
    check(correct==totals['signed'] and after_gap==totals['resumption'], 'reverse observations')
    check((8*correct-F(11,2)-h)/(1+h)==totals['net_per_tick'], 'immediate choice ledger')


def compare(pair, q, p, h=rates.H):
    genome = table(*pair)
    check(exact.classify(genome)==(exact.TOGGLE if pair==FULL else exact.CLEAN),
          'wrong completion')
    if not q and not p:
        # Fixed worlds include transient classes unreachable from birth.
        # The clean observer is common to all these tables from state zero.
        check(exact.first_error(genome) is None,'reachable clean-law error')
        weights = {(i,s,m):F(int(i==2*m+(s==1)),4) for i,s,m in KEYS}
        totals = dict(signed=F(1),resumption=F(1),other=F(1),
                      net_per_tick=(F(5,2)-h)/(1+h), exposed=F(0))
        backcheck(pair,weights,q,p,h,totals)
        return totals
    rows = {key:row(genome,key,q,p,h) for key in KEYS}
    n = len(KEYS)
    equations = []
    for end in KEYS:
        coeff = [sum(rows[src].get((gap,*end),F(0)) for gap in (0,1))-(src==end)
                 for src in KEYS]
        equations.append(coeff+[F(0)])
    equations.append([F(1)]*(n+1))
    if not q:
        equations.append([F(k[-1]) for k in KEYS]+[HALF])
    weights = dict(zip(KEYS,rates.solve(equations,n),strict=True))
    check(sum(weights.values())==1 and min(weights.values())>=0,'stationary weights')
    hits = [F(0),F(0)]
    net = exposed = F(0)
    for key,w in weights.items():
        i, sign, mode = key
        for (gap,k,s,_), probability in rows[key].items():
            if preferred(k)==s:
                hits[gap] += w*probability
        for cue in (-1, 1):
            take = action(i, cue)
            net += HALF*w*(-1-take+take*(8 if cue==sign else -8)-h)
            if take and cue==1 and cue!=sign:
                exposed += HALF*w
    totals = dict(signed=sum(hits), resumption=hits[1]/h, other=hits[0]/(1-h),
                  net_per_tick=net/(1+h), exposed=exposed)
    backcheck(pair,weights,q,p,h,totals)
    return totals


def comparisons():
    result=[]
    for p,q in product(rates.P,rates.Q):
        by_pair={pair:compare(pair,q,p) for pair in product(range(4),repeat=2)}
        full=by_pair[FULL]
        check(all(value==full[k] for k,value in rates.closed('switch',q,p).items()),
              'reference discrepancy')
        if q==HALF:
            check(all(row['resumption']==HALF for row in by_pair.values()),'fair resampling')
        target=full['net_per_tick']
        rivals=[row['net_per_tick'] for k,row in by_pair.items() if k!=FULL]
        best=max(rivals)
        result.append(dict(p=str(p), q=str(q), h=str(rates.H),
                           full_minus_best_other=str(target-best),
                           better_than_full=sum(v>target for v in rivals),
                           tied_with_full=sum(v==target for v in rivals),
                           rows={str(i)+str(j):{k:str(v) for k,v in row.items()}
                                 for (i,j),row in by_pair.items()}))
    return result


if __name__ == '__main__':
    import json
    print(json.dumps(comparisons(),sort_keys=True,indent=2))
