"""Recompute both predeclared physical tests and the zero-hit mechanism result."""
import unittest

from . import run as r
from .expansion import causal
from .expansion.ledger import targets
from .replication import assess, contrast
from .subjects_audit import length


class Replication(unittest.TestCase):
    data = r.HERE/'data/replication'

    def test_matched(self):
        results = assess.assess(self.data)
        self.assertEqual(results, r.assist.load(self.data/'physical.json'))
        self.assertEqual(results['assigned'],64)
        self.assertEqual(results['comparisons']['rapid_minus_static']['losses'],16)
        self.assertEqual(results['comparisons']['combined_minus_baseline']['wins'],16)

    def test_strict(self):
        path = self.data/'contrast'
        result = contrast.check(self.data,path)
        self.assertEqual(result, r.assist.load(path/'audit.json'))
        self.assertEqual(result['hits'],[])
        self.assertEqual(result['entrants'],8)
        self.assertEqual(len(result['sampled_first']),5)
        self.assertEqual(result['placements']['latest']['occupied'],0)
        self.assertEqual(result['placements']['two']['occupied'],2)
        records = {('s',s,k):dict(active=int(k in ('replay','only_row','other_without_gain')))
                   for s in (0,1) for k in contrast.TRIALS}
        self.assertTrue(contrast.hit(records,'s'))
        records['s',1,'silent_row']['active']=1
        self.assertFalse(contrast.hit(records,'s'))

    def test_two_readings_any_rows(self):
        b = [0]*length(4)
        b[length(1)]=1
        b[length(3)]=-1
        b[length(3)+2]=1
        b[length(3)+11]=1
        self.assertEqual(targets(b,4),8)
        for k in (length(1)+9,length(1)+11,length(3)+9,length(3)+13,length(3)+15):
            b[k]=1
            self.assertEqual(targets(b,4),0)
            b[k]=0
        b[length(3)+11]=-1
        self.assertEqual(targets(b,4),0)

    def test_exploratory_wider_intervention(self):
        for name, survivor in [('discovery','1141044428'),('replication','1150340351')]:
            path = self.data.parent/name/'wide'
            result = causal.verify(self.data.parent, name, 'wide', path)
            self.assertEqual(result, r.assist.load(path/'audit.json'))
            self.assertEqual(result['hits'], [survivor])
            other = r.assist.load(path/'alt-receipt.json')
            for table in causal.FILES:
                self.assertEqual(r.digest(path/table), other[table])

    def test_recovery(self):
        result = r.assist.load(self.data.parent/'verification/recovery.json')
        self.assertEqual(result['joins'],[1,1,3,3])
        self.assertNotEqual(result['main']['binary'],result['alt']['binary'])
        for k in ('control','mixed'):
            self.assertTrue(result[k]['entry_active'])
            self.assertTrue(result[k]['state3_sha256'])
