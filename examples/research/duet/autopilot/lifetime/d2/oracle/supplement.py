"""Post hoc tightening by convex aggregation, keeping both orientations together."""
from fractions import Fraction

from .benchmark import require


def compressed(d, upper, turns=96, grid=4096):
    """Bound the full posterior using an even threshold grid, with integer weights."""
    require(d>=2 and turns>=1 and grid>=2 and grid%2==0, 'compression arguments')
    active,closed = [(1,1)],0
    denominator, cumulative = 2,0
    factor = 16*d*(grid if upper else 1)
    for k in range(turns):
        here = closed + sum(b-a for a,b in active)
        cumulative += here
        if k+1==turns:
            break
        left = [0]*(1+grid//2)
        right = [0]*(1+grid//2)
        for a,b in active:
            x,y = (d-1)*a-b,(d-1)*b-a
            if x<=0:
                closed += b-a
                continue
            for u,v in ((8*x,8*y),(7*x,y),(x,7*y)):
                if u>v:
                    u,v = v,u
                weight = u+v
                j,rem = divmod(grid*u,weight)
                if upper:
                    # Split between the adjacent grid endpoints at fixed mean.
                    left[j] += weight-rem
                    if rem:
                        left[j+1] += rem
                else:
                    # Replace each bin by its weighted mean threshold.
                    left[j] += u
                    right[j] += v
        if upper:
            active = [(j*w,(grid-j)*w) for j,w in enumerate(left) if w]
        else:
            active = [(a,b) for a,b in zip(left,right,strict=True) if b]
        closed *= factor
        denominator *= factor
        cumulative *= factor
    return Fraction(-3*turns,2)+Fraction(9*cumulative,4*denominator)
