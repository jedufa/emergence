"""Small algebra, controls and implementation cross-checks."""
import unittest
from . import assay as a, controls, report, scalar


class Confidence(unittest.TestCase):
    def test_equal_adjacent_disagreement(self):
        switch = 1/32
        shock = 2/8*7/8
        self.assertEqual(switch*(1-shock)+(1-switch)*shock,121/512)
        self.assertGreater((1-2*switch)**2*(1-2/8)**2, (1-242/512)**2)

    def test_calibration(self):
        for h in a.PRIMARY:
            self.assertGreater(a.ideal(h+'L'),9/16)
            self.assertLess(a.ideal(h+'LL'),7/16)
        u,v = a.CALIBRATED
        self.assertGreater(a.ideal(u+'L'),9/16)
        self.assertLess(a.ideal(v+'L'),7/16)
        self.assertLess(a.ideal('GL'),.5)
        self.assertGreater(a.ideal('GGL'),9/16)

    def test_control(self):
        code = a.witness()
        t = a.archive.machine(code, True)
        self.assertEqual(a.masks(t)[0], 0xe3f)
        self.assertEqual(a.gradient(t, 0), 31)
        self.assertEqual(a.gradient(t, 2), 0)
        self.assertEqual(a.masks(t)[0],scalar.mask(scalar.decode(code)))
        for name, competitor in controls.alternatives():
            if 'strength' not in name:
                self.assertEqual(a.masks(competitor)[0], 0)
                self.assertFalse(any(a.gradient(competitor,k) for k in a.SIGNS))

    def test_repeat(self):
        code = a.witness()
        for repeat in (True,False):
            _,_,lives = report.batch(repeat)
            other = tuple(scalar.new_lives(repeat))
            self.assertEqual(lives,tuple(tuple((k+1,y) for k,y in life) for life in other))
            self.assertEqual(a.score(code,lives)[12],scalar.total(scalar.decode(code),other))

    def test_death(self):
        life = [((0,False),)*18]
        self.assertEqual(a.play([((1,0,0),)*3],life), (-70,0,0,7,7))
        self.assertEqual(a.score('-', life), (0,)*17)

    def test_paired(self):
        self.assertEqual(report.compare([0,1,-1,0]),dict(net=0,wins=1,losses=1,ties=2,p=1))
