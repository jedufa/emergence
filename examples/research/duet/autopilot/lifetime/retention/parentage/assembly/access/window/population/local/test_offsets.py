"""Cross-check the census phase sweep using small, explicit examples."""
from unittest import TestCase
from . import offsets as o


class PhaseTest(TestCase):
    def test_radius(self):
        for i in range(1024):
            self.assertEqual([x.bit_count() for x in o.disks(i)], [4,12,24,40])
        for i in (0,15,508,992,1023):
            for d, mask in enumerate(o.disks(i), 1):
                expected = {p for p in range(1024) if 0 < o.f.lattice(i, p) <= d}
                self.assertEqual(mask, sum(1 << p for p in expected))

    def test_gap_clock(self):
        a = o.h.START
        key = ('r', 't')
        opened, closed = o.interval_clock({key: [(a+1, a+3), (a+4, a+6)],
                                           ('r','r'): [(a+2,a+3)],
                                           ('a','b'): [(a,a+3)]})
        self.assertEqual(opened, {a+4:{key:a+4}, a+7:{key:o.h.STOP+1}})
        self.assertEqual(closed, {a+5:{key}, o.h.STOP+2:{key}})

    def test_repeated_hits(self):
        c = o.Totals()
        c.add([(3,0,10,5), (5,0,None,0)])
        c.add([(4,1,10,3), (4,0,None,0)])
        c.add([])
        result = c.report()
        self.assertEqual((result['events'], result['hits'], result['far_hits']), (1,2,1))
        self.assertEqual((result['windows'], result['informative']), (3,2))
        self.assertEqual((result['abundance'], result['near']), (.25,.75))
