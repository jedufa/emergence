"""Small regressions for the fixed-input restoration tests."""
import json
import unittest
from . import channel as c


class Channel(unittest.TestCase):
    def test_address(self):
        self.assertEqual(c.swap('s234',1,'3','4'),'s244')
        for change in [(1,'2','4'),(1,'3','3'),(3,'3','4')]:
            with self.assertRaisesRegex(ValueError,'restoration site mismatch'):
                c.swap('s234',*change)

    def test_combinations(self):
        x=json.loads((c.HERE/'channel.json').read_bytes())
        self.assertEqual(x['plan_sha256'],c.o.sha256((c.HERE/'CHANNEL.md').read_bytes()).hexdigest())
        cells=x['restored']
        self.assertEqual(len(set(map(tuple,cells['retained']))),32)
        self.assertEqual(cells['changed'],cells['directed'])
        self.assertEqual(cells['directed'],[[],[17],[29],[29,17]])
        self.assertEqual(cells['joint'],[[]])
        self.assertEqual(x['locations']['51_67']['stored'],[5])
        self.assertEqual(x['locations']['original']['motor'],[5])
        gain,=x['additional_retention']['gains']
        self.assertEqual(gain['widths'],[4,5])
        self.assertTrue(gain['tests']['width']['retained'])
        self.assertFalse(gain['tests']['shared']['retained'])


if __name__=='__main__':
    unittest.main()
