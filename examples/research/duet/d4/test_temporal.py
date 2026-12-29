"""Recompute the equal-exposure assays from published population ledgers."""
import unittest

from . import audit, bottleneck, layout_cost, persistence, residual, run as r


class Temporal(unittest.TestCase):
    data = r.HERE/'data'

    def agreement(self, folder, table, key='results'):
        primary = r.assist.load(folder/'receipt.json')
        other = r.assist.load(folder/'alt-receipt.json')
        self.assertEqual((primary['mode'],other['mode']), ('main','alt'))
        self.assertNotEqual(primary['binary'],other['binary'])
        for k in ('driver','design','parent',key):
            self.assertEqual(primary[k],other[k])
        self.assertEqual(other[key],r.digest(folder/table))

    def test_equal_exposures(self):
        path = self.data/'persistence'
        self.agreement(path, 'outcomes.csv', 'outcomes')
        x = persistence.check(path)
        self.assertEqual(x, r.assist.load(path/'audit.json'))
        self.assertEqual((x['entrants'],x['cases']), (15,720))
        self.assertEqual([x['schedules'][s]['intact']['copies'] for s in persistence.SCHEDULES],
                         [0,0,4,4,3,1,4,0])

    def test_late_selection_and_recovery(self):
        path = self.data/'bottleneck'
        self.agreement(path, 'trials.csv')
        groups = bottleneck.check(self.data/'persistence',path)
        self.assertEqual([{k:str(v) for k,v in x.items()} for x in groups],audit.rows(path/'groups.csv'))
        self.assertEqual([x['occupied'] for x in groups],[4,4,0,0,0,0,4,4,0,1,1,0])

    def test_residual(self):
        path = self.data/'residual'
        self.agreement(path, 'readouts.csv')
        result = residual.check(path)
        self.assertEqual(result, r.assist.load(path/'audit.json'))
        self.assertEqual(result['investigator']['misses'], [1140564972])
        self.assertEqual([k for k,v in result['surviving']['1140564972'].items() if v],
                         ['intact','six','no_subtract'])

    def test_layout_cost(self):
        for mode in ('main','alt'):
            path = self.data/'layout-cost'/mode
            self.assertEqual(layout_cost.audit(path),r.assist.load(path/'summary.json'))
