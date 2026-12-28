"""Small public invariants. Complete replay requires the private work directory."""
import json
import unittest
from . import run as a, reverse


class Assembly(unittest.TestCase):
    def test_synthetic_reversion(self):
        step=dict(changes=dict(positions=[1],widths=[1,1]),old='s3333333333',new='s3433333333')
        self.assertEqual(reverse.restore(step['new'],step),step['old'])
        with self.assertRaisesRegex(ValueError,'lost site'):
            reverse.restore(step['old'],step)

    def test_census(self):
        x=json.loads((a.HERE/'summary.json').read_bytes())
        self.assertEqual(x['people'],217114)
        self.assertEqual(x['hits'],7)
        self.assertEqual(x['entry_hits'],0)
        self.assertEqual(x['earlier_frozen'],0)
        self.assertEqual(x['parent_decisions'],[10,60])
        self.assertEqual(x['donor_choices'],[10,10,0,0])
        self.assertEqual(x['passing_pairs'],1)
        self.assertEqual(x['grid']['shape'],[144,128])
        for path in x['paths']:
            self.assertEqual(path['gains'],1)
            self.assertEqual(path['losses'],0)

    def test_conditional_reversals(self):
        x=json.loads((a.HERE/'reversions.json').read_bytes())
        self.assertEqual([u['first_wrong'] for u in x['reversions']],[None,21,21,19])
        self.assertTrue(all(u['first_between']==305 for u in x['reversions']))
        self.assertTrue(all(u['terminal']==x['reversions'][0]['terminal'] for u in x['reversions']))
        self.assertEqual(x['physical']['both'],0)


if __name__=='__main__':
    unittest.main()
