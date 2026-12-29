"""Exact calendar of offers, with an independent forward policy evaluator."""
from collections import defaultdict

from ..patience import select as s

HORIZONS = (24,48,72,96)
# Multiplying every turn by D makes even a randomized boundary integral.
LAWS = {'stationary':(1,), 'slow':tuple(range(12,20)), 'fast':tuple(range(3,8))}
require = s.require


def targets(name,good,left):
    if name == 'stationary' or left>1:
        return ((good,max(left-1,1),len(LAWS[name])),)
    return tuple((1-good,d,1) for d in LAWS[name])


def forward(name,horizon,policy):
    """Propagate integer mass one step at a time, including declined turns."""
    choices = LAWS[name]
    den = 2*len(choices)
    mass = {(x,n,0,policy['initial']):1 for x in range(2) for n in choices}
    total = 0
    for tick in range(horizon):
        new = defaultdict(int)
        for (x,n,h,wait),m in mass.items():
            total -= m
            if wait:
                pause = wait-1
            else:
                total += m*(5 if x else -7)
                if 'cells' in policy:
                    h,pause = policy['cells'][2*h+x]
                else:
                    pause = policy['gain'] if x else policy['early' if tick<policy['age'] else 'late']
            for level,d,mul in targets(name,x,n):
                new[level,d,h,pause] += m*mul
        total *= len(choices)
        den *= len(choices)
        mass = new
        require(sum(mass.values())==den,'forward mass')
    return total,den


class Values:
    """Value relative to always resting, conditional on gathering now."""
    def __init__(self,name):
        self.name = name
        self.law = LAWS[name]
        self.d = len(self.law)
        self.width = max(self.law)
        self.size = 2*self.width
        self.scale = [self.d**n for n in range(98)]
        self.zero = (0,)*self.size
        self.kernels = {k:self.jump(k) for k in range(18)}
        self.starts = {}
        for k,rules in self.kernels.items():
            w = defaultdict(int)
            for x in (0,1):
                for left in self.law:
                    for j,q in rules[x*self.width+left-1]:
                        w[j] += q
            self.starts[k] = list(w.items())

    def jump(self,k):
        # Build counts of hidden successors after k transitions by paths.
        out = []
        for i in range(self.size):
            x,left = divmod(i,self.width)
            states = {(x,left+1):1}
            for _ in range(k):
                nxt = defaultdict(int)
                for (y,n),m in states.items():
                    for level,remaining,mul in targets(self.name,y,n):
                        nxt[level,remaining] += m*mul
                states = nxt
            require(sum(states.values())==self.scale[k],'transition mass')
            out.append([(self.width*y+n-1,m) for (y,n),m in states.items()])
        return out

    def segment(self,history,n,good,delay):
        end = self.width
        extra = (5 if good else -7)*self.scale[n]
        length = 1+delay
        if n<=length:
            return (extra,)*end
        child = history[n-length]
        low = good*end
        kernel = self.kernels[length]
        return tuple(extra+sum(m*child[j] for j,m in row) for row in kernel[low:low+end])

    def policy(self,cells):
        """Both bit values use only shorter suffixes."""
        history = [[self.zero],[self.zero]]
        for n in range(1,97):
            for h in range(2):
                out = ()
                for x in range(2):
                    bit,wait = cells[2*h+x]
                    out += self.segment(history[bit],n,x,wait)
                history[h].append(out)
        return history[0]

    def value(self,history,n,delay):
        den = 2*self.scale[n+1]
        num = -n*den
        if delay<n:
            data = history[n-delay]
            num += sum(w*data[i] for i,w in self.starts[delay])
        return num,den

    def constants(self):
        for loss in s.WAITS:
            for gain in s.WAITS:
                values = self.policy(((0,loss),(0,gain))*2)
                for h in HORIZONS:
                    for start in s.WAITS:
                        yield h,(start,loss,gain),self.value(values,h,start)

    def calendar(self):
        # p = number of last offers that use the second loss wait.
        # All horizons sharing p use the same backward table.
        for late in s.WAITS:
            suffix = self.policy(((0,late),(0,0))*2)
            for p in range(97):
                for early in s.WAITS:
                    history = suffix[:p+1]
                    for n in range(p+1,97):
                        history.append(self.segment(history,n,0,early)+self.segment(history,n,1,0))
                    for h in HORIZONS:
                        if h>=p:
                            for start in s.WAITS:
                                yield h,(h-p,early,late,start),self.value(history,h,start)
