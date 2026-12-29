"""Small regressions independent of the private lineage reconstruction."""
import json
import unittest
from . import origin as o


class Origin(unittest.TestCase):
    def test_onsets(self):
        h=o.history([True,False,True,True,False,True])
        self.assertEqual((h['first'],h['start'],h['gains'],h['losses']),(0,5,2,2))
        self.assertEqual(o.history([False,True])['start'],1)
        with self.assertRaisesRegex(ValueError,'terminal miss'):
            o.history([True,False])

    def test_allele_loss_and_return(self):
        marker=dict(uid=2,side=1,new='s32',changes=dict(positions=[1]))
        start=[(1,0,'s'),(2,1,'s32')]
        self.assertTrue(o.preserved(start+[(3,0,'s42')],marker))
        self.assertFalse(o.preserved(start+[(3,0,'s'),(4,1,'s32')],marker))
        self.assertFalse(o.preserved(start+[(3,0,'s33'),(4,1,'s32')],marker))
        self.assertIsNone(o.preserved([(2,0,'s32')],marker))

    def test_results(self):
        x=json.loads((o.HERE/'origin.json').read_bytes())
        self.assertEqual(x['plan_sha256'],o.sha256((o.HERE/'ORIGIN.md').read_bytes()).hexdigest())
        for obs in x['cohorts'].values():
            values=[obs['calls'][k]['count'] for k in o.PROPERTIES]
            self.assertEqual(values,sorted(values,reverse=True))
        self.assertEqual([x['cohorts']['entry']['calls'][k]['count'] for k in o.PROPERTIES],
                         [234,9,7,0])
        for h in x['paths']:
            self.assertLess(h['retained']['start'],h['directed']['start'])
            self.assertLess(h['directed']['start'],h['joint']['start'])
        for group in x['continuity'].values():
            for record in group:
                self.assertEqual(record['continuous'],record['physical'])


if __name__=='__main__':
    unittest.main()
