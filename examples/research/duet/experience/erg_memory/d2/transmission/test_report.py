"""Paired fate, cancellation and nested-prefix checks."""
import unittest
from . import report as r


class TransmissionTest(unittest.TestCase):
    def test_strict_boundary(self):
        for sign in (-1,1):
            self.assertFalse(r.cell(12,10,5,5,4,sign*10,50)['above_five'])
            value=r.cell(12,10,5,5,4,sign*10,51)
            self.assertTrue(value['above_five'])
            self.assertEqual(value['exchange_net'],0)
            self.assertEqual(value['neither'],4)
        self.assertTrue(r.cell(12,10,5,6,4,-10,100)['opposite_directions'])

    def test_bad_fates(self):
        for args in [(3,3,2,2,0),(3,2,2,2,3),(3,4,2,2,1)]:
            with self.assertRaises((ValueError,AssertionError)):
                r.cell(*args,20,30)

    def test_nesting(self):
        data=r.v.read(r.d.HERE/'results.json')
        self.assertEqual(data['usage']['assignments'],61440)
        self.assertEqual(data['usage']['failed_attempts'],0)
        self.assertEqual(len(data['quarters']),4)
        for k,total in data['total'].items():
            parts=[q[k] for q in data['quarters'].values()]
            for key in ('exchange_only','ordinary_only','exchange_ticks','reading_ticks'):
                self.assertEqual(total[key],sum(p[key] for p in parts))
            self.assertEqual(data['tests'][k],dict(both_signs=True,large_reading=4,two_way=True))
            self.assertTrue(all(p['reading_ticks']>5*abs(p['exchange_ticks']) for p in parts))
