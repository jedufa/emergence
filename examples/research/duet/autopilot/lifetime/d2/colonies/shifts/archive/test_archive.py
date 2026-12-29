"""Independent comparators for the two-gap screen and its specificity limits."""
import json
import unittest
from . import calibrate, capacity as c, extensions as e, probe as p, run as r


class GapAssessment(unittest.TestCase):
    def test_receipts(self):
        r.validate(json.loads((r.HERE/'results.json').read_bytes()))
        self.assertEqual(calibrate.report(),json.loads((r.HERE/'controls.json').read_bytes()))

    def test_constructed_witness(self):
        for initial in p.SIGNS:
            g=e.witness(initial)
            d=p.assess(g)
            self.assertEqual((d['paired'],d['intact'],d['recent'],d['swapped']),(8,32,16,0))
            self.assertEqual(d['no_first_paired'],0)
            self.assertFalse(d['natural'])
            self.assertTrue(p.passes(g))
            self.assertFalse(p.passes(g,False))
            self.assertFalse(p.passes(g,True,2,2))
            self.assertEqual(e.challenge(g,mode='third')['answers'],64)
            self.assertEqual(e.challenge(g,mode='transfer')['changed_answers'],0)

    def test_two_walkers(self):
        # The second walker updates by energy delta and checks every probe separately.
        g = e.witness(1)
        for h in [0,467577862810277985,g]+[g^(1<<j) for j in range(12,60)]:
            for a,b in r.GAPS:
                for active in (False,True):
                    main=p.assess(h,active,a,b)
                    other=e.challenge(h,active,'second',learn=a,test=b)
                    for key in ('complete','answers','ready','paired','natural','unfiltered','passes'):
                        self.assertEqual(main[key],other[key])
                    self.assertEqual(bool(main['passes']),p.passes(h,active,a,b))

    def test_comparators(self):
        for initial in p.SIGNS:
            for kind in ('persist','reset','toggle','once'):
                d=e.challenge(None,kind=kind,initial=initial,mode='second')
                self.assertEqual((d['answers'],d['paired'],d['ready']),(16,0,8))
            recall=[e.challenge(None,kind='recall',initial=initial,mode=m)['answers'] for m in e.MODES]
            self.assertEqual(recall,[32,32,128,64])

    def test_bound(self):
        for initial in p.SIGNS:
            for size in (6,8):
                table=c.witness(size,initial)
                self.assertEqual(len({tuple(w) for w in c.verify(size,initial).values()}),size)
                for mode in e.MODES:
                    d=e.challenge(None,mode=mode,machine=table)
                    self.assertEqual(d['paired'],d['pairs'])
                self.assertEqual(c.stable_then_flip(table),1 if size==8 else -1)

    def test_ledger(self):
        g = e.witness(1)
        self.assertEqual(p.gap(p.program(g),0,3),(0,3))
        self.assertEqual(p.gap(p.program(7),0,3),(0,30))
        self.assertIsNone(p.signed(p.program(7),0,10,-1,1,1))
        for bad in (-1,2,5,1<<60):
            with self.assertRaises(ValueError):
                p.assess(bad)
        with self.assertRaises(ValueError):
            p.assess(g,True,0,1)
