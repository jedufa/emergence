"""Exact transfer returns with a 1/d reversal hazard and 1/8 intake noise."""
from collections import defaultdict
from fractions import Fraction
from math import gcd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def machine(table, d, turns=96):
    """Propagate z = signed weight times target. Integrate over the final flip too."""
    k = len(table)//2
    require(k and len(table)==2*k and all(0<abs(v)<=k for v in table), 'invalid table')
    require(d>=2 and turns>=1, 'hazard or horizon')
    mass = {-1:1, 1:1}
    denominator, total = 2, 0
    for _ in range(turns):
        nxt = defaultdict(int)
        total *= 16*d
        for z,n in mass.items():
            same = 1 if z>0 else -1
            base = 2*(abs(z)-1)
            good = 7 if z>0 else 1
            for count,energy,after in ((8,-1,z), (8-good,-8,same*table[base]),
                                       (good,4,same*table[base+1])):
                nxt[after] += n*count*(d-1)
                nxt[-after] += n*count
                total += n*count*energy*d
        denominator *= 16*d
        require(sum(nxt.values())==denominator, 'state mass')
        mass = nxt
    return Fraction(total,denominator)


def extend(active, closed, d, cap):
    """Prepend one observation. Each unresolved row represents (+a,−b), a<=b."""
    updated = defaultdict(int)
    closed *= 16*d
    for (a,b),weight in active.items():
        # Multiply by the target transition, then the observation likelihood.
        x, y = (d-1)*a-b, (d-1)*b-a
        if x<=0:
            # Both coefficients now nonpositive. Additional evidence cannot
            # change the best sign. All three extensions have equal bounds.
            closed += weight*16*d*(b-a)
            continue
        for left,right in ((8*x,8*y),(7*x,y),(x,7*y)):
            if left>right:
                left,right = right,left
            scale = gcd(left,right)
            key = left//scale,right//scale
            if len(updated)>=cap and key not in updated:
                return None
            updated[key] += scale*weight
    return updated,closed


def bounds(d, turns=96, lookback=32, cap=100_000):
    """Enclose the best one-sign expected total with a finite observation suffix."""
    require(d>=2 and turns>=1 and lookback>=0 and cap>=1, 'bounds arguments')
    active, closed = {(1,1):1},0
    depth, denominator, prior_sum = 0,2,0
    while True:
        # Absolute signed joint mass with a fair prior versus a revealed target.
        lo = closed + sum((b-a)*w for (a,b),w in active.items())
        hi = closed + sum((a+b)*w for (a,b),w in active.items())
        require(0<=lo<=hi<=denominator, 'posterior range')
        if depth==min(lookback,turns-1) or not active:
            break
        step = extend(active,closed,d,cap)
        if step is None:
            break
        active,closed = step
        prior_sum = (prior_sum+lo)*16*d
        denominator *= 16*d
        depth += 1
    # The first depth+1 offers have at most depth prior observations.
    exact = prior_sum+lo
    remaining = turns-1-depth
    def energy(tail):
        absolute_mean = Fraction(exact+remaining*tail,denominator)
        return Fraction(-3*turns,2)+Fraction(9,4)*absolute_mean
    return depth,len(active),energy(lo),energy(hi)
