import unittest,random
from fractions import Fraction as Q
from .run import fit,discover,predict,metric,features,RATES,MEANS
class Finder(unittest.TestCase):
    def test_equal_values_stay_together(self):
        y={0:1,1:0,2:0,3:1};v={0:5,1:5,2:5,3:7}
        f=fit(v,y)
        self.assertEqual(len({predict(q,f) for q in (5,5,5)}),1)
    def test_clean_separation(self):
        y={i:int(i%2==0) for i in range(24)}
        x={s:{'ab':Q(10*y[s]),'noise':Q(s)} for s in y}
        m=discover(x,y)
        self.assertEqual(m['selected'],dict(feature='ab',direction='ge',cutoff='5'))
        self.assertEqual(discover(dict(reversed(list(x.items()))),y),m)
        self.assertEqual(m['cross_validation'][0]['f1'],'1')
    def test_low_support_abstains(self):
        self.assertIsNone(discover({0:{}},{0:1})['selected'])
    def test_exact_against_exhaustive(self):
        g=random.Random(90483)
        for _ in range(100):
            y={k:g.randrange(2) for k in range(20)}
            v={k:Q(g.randrange(-3,4),g.randint(1,4)) for k in y}
            def score(flags):
                tp=sum(y[k]*z for k,z in flags.items())
                fp=sum(flags.values())-tp
                return metric(tp,fp,sum(y.values())),-fp
            best=max(score({k:int((u>=x)==b) for k,u in v.items()}) for x in set(v.values())|{max(v.values())+1} for b in (True,False))
            model=fit(v,y)
            self.assertEqual(score({k:predict(z,model) for k,z in v.items()}),best)
    def test_feature_interface_ignores_labels(self):
        from .run import STRUCT
        frame=dict.fromkeys(MEANS+RATES+['decisions'],1)
        census=dict.fromkeys(STRUCT+['living'],1)
        a=features([frame]*24,census)
        b=features([dict(frame,seed=1,end=500)]*24,dict(census,restricted=8,seed=2,end=0))
        self.assertEqual(a,b)
        self.assertTrue(all('seed' not in s for s in a))
if __name__=='__main__': unittest.main()
