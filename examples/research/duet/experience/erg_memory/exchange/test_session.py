"""Public verification is offline and counts repeated panels only as work."""
from copy import deepcopy
import unittest

if __package__:
    from . import session as q
else:
    import session as q


class Checks(unittest.TestCase):
    def records(self):
        return {name:({'founders':8192,'max_batch_width':128},
                      {'rows':{'committed_rows':100*k},'state':'completed',
                       'audit_state':'verified_complete',
                       'performance':dict(active_batch_seconds=k*4,elapsed_seconds=k*5,
                                          failed_attempts=0,logical_world_ticks=k*300,
                                          physical_world_ticks=k*200)})
                for k,name in enumerate(q.FRESH[:2],1)}

    def test_accounting(self):
        data = self.records()
        data['earlier'] = deepcopy(data[q.FRESH[0]])
        data['earlier'][1]['prior_hold'] = {}
        self.assertEqual(q.summarize(data)['rows'],400)
        out = q.performance(data)
        self.assertEqual(out['rows'],300)
        self.assertEqual(out['physical_ticks_per_elapsed_seconds'],40)
        self.assertEqual(out['physical_ticks_per_active_batch_seconds'],50)
        self.assertAlmostEqual(out['physical_savings_fraction'],1/3,6)

    def test_incomplete(self):
        for key,bad in [('state','held'),('audit_state','pending'),('prior_hold',{})]:
            rows = self.records()
            rows[q.FRESH[0]][1][key] = bad
            with self.assertRaises(ValueError):
                q.performance(rows)

    def test_records(self):
        x = q.verified()
        self.assertEqual(x['paired'],15)
        self.assertEqual(x['sharp'],14)
        self.assertGreaterEqual(x['complete']['panels'],27)
        self.assertEqual(x['fresh']['panels']+len(x['missing']),len(q.FRESH))


if __name__ == '__main__':
    unittest.main()
