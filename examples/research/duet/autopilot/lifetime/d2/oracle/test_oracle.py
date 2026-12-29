"""Forward enumeration checks independent of the backward posterior recursion."""
from collections import Counter
from fractions import Fraction
from itertools import product
import unittest

from . import run as r


def outcomes(h,d):
    for x,flip,rev in product((-1,1),(False,True),(False,True)):
        good = (h==x) != flip
        yield x,good,(-h if rev else h),(1 if flip else 7)*(1 if rev else d-1)


def explicit_machine(table,d,turns):
    mass = Counter({(1,-1):1, (1,1):1})
    total = Fraction()
    for _ in range(turns):
        nxt = Counter()
        payment = 0
        for (w,h),n in mass.items():
            for x,good,target,factor in outcomes(h,d):
                take = w*x>0
                payment += n*factor*(-1+(5 if good else -7)*take)
                after = x*table[2*(abs(w)-1)+good] if take else w
                nxt[after,target] += n*factor
        total += Fraction(payment,sum(nxt.values()))
        mass = nxt
    return total


def explicit_histories(d,turns,depth):
    """Fixed positive designation suffices to generate the observation law."""
    paths = Counter({((-1,),()):1, ((1,),()):1})
    lo = hi = Fraction()
    for t in range(turns):
        hidden,shown = Counter(),Counter()
        nxt = Counter()
        for (targets,seen),n in paths.items():
            start = max(0,t-depth)
            suffix = seen[start:]
            side = targets[start] if start else None
            h = targets[-1]
            hidden[suffix] += n*h
            shown[side,suffix] += n*h
            if t+1<turns:
                for x,good,target,factor in outcomes(h,d):
                    signal = 0 if x<0 else (1 if good else -1)
                    nxt[targets+(target,), seen+(signal,)] += n*factor
        for_lower = sum(abs(v) for v in hidden.values())
        for_upper = sum(abs(v) for v in shown.values())
        lo += Fraction(for_lower,sum(paths.values()))
        hi += Fraction(for_upper,sum(paths.values()))
        paths = nxt
    return tuple(Fraction(-3*turns,2)+Fraction(9,4)*m for m in (lo,hi))


class Benchmarks(unittest.TestCase):
    def test_selected(self):
        for d,table in product(r.HAZARDS,r.selected().values()):
            self.assertEqual(r.machine(table,d),explicit_machine(table,d,96))

    def test_suffix(self):
        for d,k in product(r.HAZARDS,(0,3,5)):
            self.assertEqual(r.bounds(d,6,k)[2:],explicit_histories(d,6,k))
        self.assertEqual(r.bounds(32,6,cap=1)[2:],explicit_histories(32,6,0))

    def test_envelopes(self):
        for d in r.HAZARDS:
            depth,_,lo,hi = r.bounds(d,10)
            self.assertEqual(depth,9)
            self.assertEqual(lo,hi)
            for grid in (4,16,128):
                self.assertLessEqual(r.compressed(d,False,10,grid),lo)
                self.assertGreaterEqual(r.compressed(d,True,10,grid),hi)

    def test_no_predictive_signal(self):
        self.assertEqual(r.bounds(2)[2:],(-144,-144))
        for table in r.selected().values():
            self.assertEqual(r.machine(table,2),-144)
            self.assertEqual(r.machine(table,32,1),Fraction(-3,2))

    def test_fast_hazard(self):
        target = Fraction(-2421,50)+Fraction(81,50)*Fraction(3,8)**96
        self.assertEqual(r.machine([-1,1],8),target)
        for upper in (False,True):
            self.assertEqual(r.compressed(8,upper),target)
        self.assertEqual(r.interval(target,target),['-48.420000000','-48.419999999'])


if __name__ == '__main__':
    unittest.main()
