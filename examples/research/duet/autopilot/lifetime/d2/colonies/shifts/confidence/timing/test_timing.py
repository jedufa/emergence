"""Small independent checks on the distinction between the two kinds of memory."""
import csv
from fractions import Fraction as F
import unittest
from . import draws, generate as g, placement, populations, transmission
from . import exposure, living
from .selected import generate as selected

class TimingTests(unittest.TestCase):
    def test_same_scheduled_hazard(self):
        self.assertEqual(F(4,5)*F(20,512),F(1,32))
        self.assertEqual(F(1,5)*F(80,512),F(1,32))
        self.assertEqual(F(16,512),F(1,32))

    def test_posterior_by_enumeration(self):
        # Sum the joint probabilities of all hidden sign paths, including
        # the step before the readout, independently of the recursive filter.
        from itertools import product
        for arm in (0,1):
            for pattern in ('GGL','GGG','GGLL','LGGL'):
                for gap in (1,2,len(pattern)-1):
                    total=good=F(0)
                    for signs in product((0,1),repeat=len(pattern)+1):
                        mass=F(1,2)
                        for j,s in enumerate(signs):
                            if j:
                                h=(F(0) if j==gap else F(5,128)) if not arm else (
                                    F(5,32) if j==gap else F(0))
                                mass*=h if signs[j-1]!=s else 1-h
                            if j<len(pattern):
                                mass*=F(7 if s==(pattern[j]=='G') else 1,8)
                        total+=mass
                        good+=mass*F(7 if signs[-1] else 1,8)
                    self.assertEqual(good/total,placement.pay(pattern,arm,gap))

    def test_clock_is_private_and_does_not_change_default(self):
        for alt in (True,False):
            src=g.driver(alt)
            self.assertEqual(src.count('int change=modes(512)<threshold;'),1)
            self.assertIn('if(x.pause>=0) ++x.pause;',src)
            self.assertIn('period<0) ? 16',src)
            self.assertNotIn('pause',src.split('const auto& z=x.g.code;',1)[1])
            self.assertIn('branch(id,pop,live,2,1)',g.driver(alt,flat=True))

    def test_timing_and_order_are_distinct(self):
        t=populations.l.archive.machine(selected.CODE,True)
        self.assertEqual([draws.strict(t,0,n) for n in range(1,6)],[4]*5)
        for bit,value in [(67,0),(100,4)]:
            k=bit//3
            code=selected.CODE[:k]+'2'+selected.CODE[k+1:]
            self.assertEqual(int(selected.CODE[k])^(1<<(bit%3)),2)
            v=populations.l.archive.machine(code,True)
            self.assertEqual([draws.strict(v,0,n) for n in range(1,6)],[value]*5)
        unchanged=placement.adjusted(populations.pauses.order.search(
            g.family.selection(12000095)[0]),1,False)
        self.assertEqual(unchanged,(F(43,50),)*2)

    def test_exposure_accounting(self):
        folder=g.HERE/'first'
        raw=next(x for x in (folder/'13000000.txt').read_text().splitlines() if x.startswith('b '))
        populations.branch(raw,0)
        i=len(populations.l.archive.FIELDS)+2
        for pos in (i,i+2,i+4):
            words=raw.split()
            words[pos]=str(1+int(words[pos]))
            with self.assertRaises(ValueError):
                populations.branch(' '.join(words),0)

    def test_three_meals_are_not_forced(self):
        tab=populations.l.archive.machine('0'*56,True)
        self.assertEqual(placement.characterize(tab,'GGL'),(set(),{}))
        self.assertEqual(placement.characterize(tab,'LGGL'),(set(),{}))
        self.assertEqual(draws.score(None),dict.fromkeys(draws.FLAGS,0))

    def test_sum_of_components(self):
        from itertools import product
        for rr,rc,cr,cc in product(range(2),repeat=4):
            x=transmission.effect([dict(present=v) for v in (rr,rc,cr,cc)],'present')
            self.assertEqual(x['resident']+x['offspring'],rr-cc)
            self.assertEqual(x['offspring']-x['resident'],cr-rc)
        with self.assertRaisesRegex(ValueError,'prebirth'):
            transmission.join([dict(id=1,births=0)]*4,[dict(id=1,births=1)]*4)

    def test_free_living_path(self):
        root=g.HERE/'first'
        sample=next(path for path in sorted((root/'exposure').glob('*.csv'))
                    if path.stat().st_size>10000)
        with sample.open() as f:
            rec=next(x for x in csv.DictReader(f) if x['next_cue'] in ('1','-1'))
        v=[int(rec[k]) for k in living.FIELDS]
        result=living.score(v,rec['genome'],v[4],bool(int(rec['strict'])))
        self.assertEqual(result['signed'],1)
        v[-1]+=1
        with self.assertRaisesRegex(ValueError,'payoff'):
            living.score(v,rec['genome'],v[4],False)
        self.assertEqual(len(set(exposure.selected(0))|set(exposure.selected(1))),32)


if __name__=='__main__':
    unittest.main()
