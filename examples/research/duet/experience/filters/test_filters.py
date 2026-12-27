"""Small graph witnesses for energy filters, including failure of naive tests."""
from pathlib import Path
from random import Random
from struct import pack, pack_into
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import analyze as a


def serial():
    # A, A-B, B-C with opposite readout signs on the latter two units.
    g=dict.fromkeys(a.t.layout(3),0)
    g.update({("input",0):3,("input",1):2,("edge",1,0):-4,("edge",2,1):6,
              ("motor",1,0):3,("motor",2,5):4})
    return g


class FiltersTest(unittest.TestCase):
    def test_serial_is_not_an_isolated_triangle(self):
        g=serial()
        self.assertFalse(a.cohort.compare(g,(0,1,2)))
        units=a.unroll(g,3,(29,27,30))
        self.assertEqual([u.actual for u in units],[29,2,-3])
        self.assertEqual(units[1].oriented,a.RISE)
        self.assertEqual(units[2].oriented,a.OLDER)
        self.assertEqual(units[2].score,4*96)
        self.assertEqual(a.wiring(g,2),("1","1 -1","0 0 1","","",""))
        self.assertTrue(a.net_certified(units))
        with self.assertRaises(ValueError):
            _=units[0].oriented
        self.assertEqual(a.unroll(g,3,(20,))[-1].actual,0)

    def test_concealed_clipping_can_reverse_an_exact_match(self):
        # h1=A+B. h3=h1'−h0'−h2' nominally computes C−B.
        g=dict.fromkeys(a.t.layout(4),0)
        g.update({("input",0):1,("input",1):1,("input",2):1,("edge",1,0):1,
                  ("edge",3,1):1,("edge",3,0):-1,("edge",3,2):-1,("motor",3,0):1})
        u=a.unroll(g,4,(300,600,700))[-1]
        self.assertEqual((u.oriented,u.linear,u.actual),(a.OLDER,100,-177))
        self.assertTrue(u.saturated)
        self.assertEqual((u.upstream,u.bound),(2,2))
        self.assertFalse(a.net_certified([u]))
        bounded=a.unroll(g,4,(300,510,511))[-1]
        self.assertEqual(bounded.actual,1)
        self.assertFalse(bounded.saturated)

    def test_output_clip_alone_preserves_sign(self):
        g=serial()
        g["input",2]=1
        g["edge",2,1]=-1
        g["edge",2,0]=-1
        g["motor",2,5]=-1
        curve=a.unroll(g,3,(700,100,800))[-1]
        self.assertEqual((curve.oriented,curve.linear,curve.actual),(a.CURVE,1300,1023))
        self.assertTrue(curve.saturated)
        self.assertEqual((curve.upstream,curve.bound),(1,2))
        self.assertTrue(a.net_certified([curve]))

    def test_unrelated_duplicate_and_countervotes(self):
        u=a.unroll(serial(),3,(80,79,77))[-1]
        opposite=a.Unit((0,2,-2),1,2,8,4,4,False)
        counts,weights,scores=a.describe([u,u,opposite])
        self.assertEqual((counts[a.OLDER],weights[a.OLDER],scores[a.OLDER]),(2,8,-768))
        self.assertEqual(a.primitive(opposite.oriented),a.reverse(a.OLDER))
        self.assertFalse(a.net_certified([u,u,opposite]))
        self.assertTrue(a.net_certified([u,u,u,opposite]))
        self.assertEqual(a.primitive(()),())
        self.assertTrue(a.offset_free((-1,-1,2)))
        self.assertFalse(a.offset_free((0,-1,1,1)))
        self.assertFalse(a.offset_free((0,1,-1)))

    def test_sign_before_weighting(self):
        # d=+1 and r=+3. Signs disagree even though the pre-sign sum is positive.
        self.assertEqual(a.pair_votes(2,3,(23,20,21)),("opposed",-96,False))
        self.assertEqual(a.pair_votes(2,2,(23,20,21)),("opposed",0,False))
        self.assertEqual(a.pair_votes(2,3,(21,20,23)),("agree",480,True))
        self.assertEqual(a.pair_votes(2,3,(21,20,21)),("one_zero",192,True))
        self.assertEqual(a.pair_votes(2,3,(20,20,20)),("both_zero",0,True))

    def test_impulses_and_native_recurrence(self):
        rng=Random(684)
        for n in range(7):
            for age in range(7):
                g={key:rng.randrange(-6,7) for key in a.t.layout(n)}
                readings=tuple(rng.randrange(1,32768) for _ in range(age))
                units=a.unroll(g,n,readings)
                self.assertEqual(tuple(u.actual for u in units),a.t.reconstruct(g,n,readings))
                for i in range(6):
                    pulse=[int(i==j) for j in range(6)]
                    self.assertEqual(tuple((u.taps+(0,)*6)[i] for u in units),a.t.reconstruct(g,n,pulse))
                for k in range(6):
                    x=tuple(rng.randrange(1,1024) for _ in range(6))
                    for u in a.unroll(g,n,x):
                        if u.bound*max(x)<=a.LIMIT:
                            self.assertEqual(u.actual,u.linear)

    def test_native_balances(self):
        raw=bytearray(a.t.NATIVE_BYTES)
        for offset,fmt,v in [(8,"Q",99),(24,"Q",1),(31936,"I",1),(32000,"Q",300),
                             (24768,"h",47),(26816,"H",1)]:
            pack_into("<"+fmt,raw,offset,v)
        raw+=pack("<ii",0,0)+bytes(16)+pack("<4i",1,47,0,0)
        self.assertEqual(a.census(raw,99,1)[300][3],(47,))
        for offset in (8,24,24768,26816):
            changed=bytearray(raw)
            changed[offset]^=1
            with self.assertRaises(ValueError):
                a.census(changed,99,1)


if __name__=="__main__":
    unittest.main()
