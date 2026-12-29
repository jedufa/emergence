"""Local scope and checks for the historical withdrawal comparisons."""
import unittest
from . import report as r


class WithdrawalTests(unittest.TestCase):
    def test_archive(self):
        verdicts=r.archive()
        self.assertEqual(len(verdicts),4)
        self.assertEqual(set(verdicts.values()),{'INCONCLUSIVE'})

    def test_receipts(self):
        data=r.v.verify(r.HERE)
        self.assertEqual(len(data),4)
        for plan,rec in data.values():
            self.assertEqual(rec['source_revision'],r.v.PIPELINE)
            self.assertEqual(rec['rows']['committed_rows'],2048)
            rec['summary']['contrasts'][0]['positive_pairs']+=1
            with self.assertRaises(ValueError):
                r.v.check(plan,rec)

    def test_local_differences(self):
        cells=r.v.read(r.HERE/'results.json')['cells']
        for k,change in [('RF',5040),('WC',5472)]:
            q=cells[k]['793-1024']
            self.assertEqual(q['double_death_bounds'],[change,change])
            self.assertEqual(q['removal_only']+q['ordinary_only'],0)
        self.assertLess(cells['WC']['1025-2048']['removal_ticks'],0)
