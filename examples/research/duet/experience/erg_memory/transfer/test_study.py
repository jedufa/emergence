"""Cross-check post-pilot denominators and evidence binding."""
from copy import deepcopy
import unittest

from . import study as s


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = s.e.v.verify()
        cls.proofs = s.h.earlier(cls.old)

    def test_equality_not_strict(self):
        self.assertEqual(s.sign([0, 0]), 'nonpositive')
        self.assertEqual(s.sign([0, 2]), 'open')
        self.assertEqual(s.sign([1, 2]), 'positive')

    def test_conditional_reversal(self):
        groups = s.h.groups(self.old)
        values = [s.rates(c, self.proofs[k]) for k, c in groups.items()]
        self.assertFalse(values[0])
        self.assertEqual([x['both']['sign'] for x in values[1:]],
                         ['nonpositive', 'nonpositive', 'positive'])
        c = s.structural(self.old, 8192).net(groups['0_38'])
        pooled = s.h.pool(list(self.proofs.values())[1:])
        v = s.rates(c, pooled)['both']
        self.assertEqual(v['copy'], [124, 129])
        self.assertEqual(v['fresh'], [90, 93])
        self.assertEqual(v['denominator'], 161*121)
        self.assertEqual(v['scaled_gap'][0], 124*121-93*161)
        self.assertEqual(v['sign'], 'positive')

    def test_projection(self):
        old, new, result = s.e.verify()
        self.assertEqual(result, dict(WC=1, RC=1, WF=0, RF=0))
        broken = deepcopy(new)
        broken['withdrawal'][1]['state'] = 'held'
        with self.assertRaises(ValueError):
            s.e.joint(old, broken)
        broken = deepcopy(new)
        broken['withdrawal'][1]['performance']['logical_world_ticks'] += 1
        with self.assertRaises(ValueError):
            s.e.withdrawal(old, broken['withdrawal'])
