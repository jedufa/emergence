"""Exact small-sample comparisons. Each observation is one D4 origin."""
from functools import lru_cache
from math import comb, fsum, sqrt
from statistics import NormalDist

TAIL = .05 / 4 / 2


def wilson(successes, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(.975)
    centre = successes + z*z/2
    radius = z*sqrt(successes*(1-successes/n)+z*z/4)
    return [max(0.,(centre-radius)/(n+z*z)), min(1.,(centre+radius)/(n+z*z))]


@lru_cache(maxsize=256)
def lower(k,n,cutoff=TAIL):
    """Clopper-Pearson lower endpoint by inverting the binomial upper tail."""
    if k==0:
        return 0.
    weights = [comb(n,j) for j in range(k,n+1)]
    lo, hi = 0.,1.
    for _ in range(56):
        p = (lo+hi)/2
        tail = fsum(w*p**j*(1-p)**(n-j) for j,w in enumerate(weights,k))
        if tail<cutoff:
            lo = p
        else:
            hi = p
    return lo


def difference(a,n,b,m):
    """Project two binomial intervals. The four margins can be dependent."""
    if min(n,m)==0:
        return None
    return [lower(a,n)+lower(m-b,m)-1, 1-lower(n-a,n)-lower(b,m)]


def fisher(a,b,c,d):
    """Two-sided Fisher probability including all exact probability ties."""
    n,m,k = a+b,c+d,a+c
    observed = comb(n,a)*comb(m,c)
    possible = (comb(n,x)*comb(m,k-x) for x in range(max(0,k-m),min(n,k)+1))
    return sum(w for w in possible if w<=observed) / comb(n+m,k)


def sign(wins,losses):
    n = wins+losses
    return min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n)


def consistency(pattern):
    """Map portability minus schedule portability, independently of anchor."""
    a,b,c,d = pattern
    return (a*b+c*d)-(a*c+b*d)


def compare(patterns, detail=True):
    n = len(patterns)
    gaps = [consistency(p) for p in patterns]
    wins,losses = gaps.count(1),gaps.count(-1)
    a = sum(p[0] and p[3] for p in patterns)
    b = sum(p[0] for p in patterns)-a
    c = sum(p[3] for p in patterns)-a
    d = n-a-b-c
    net = (wins-losses)/n if n else None
    gain = a/(a+b)-c/(c+d) if (a+b)*(c+d)>0 else None
    if not detail:
        return net,gain
    gap_p = sign(wins,losses)
    forecast_p = fisher(a,b,c,d)
    return dict(
        consistency=dict(map_only=wins,schedule_only=losses,ties=n-wins-losses,
                         net=net,interval=difference(wins,n,losses,n),
                         p=gap_p,adjusted=min(1.,2*gap_p)),
        forecast=dict(both=a,anchor_only=b,target_only=c,neither=d,net=gain,
                      interval=difference(a,a+b,c,c+d),p=forecast_p,
                      adjusted=min(1.,2*forecast_p),among_success=wilson(a,a+b),
                      among_other=wilson(c,c+d)))
