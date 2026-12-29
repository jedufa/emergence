"""Verify the selected case without building or running a native simulation."""
from copy import deepcopy
import unittest

from . import exceptional as e


class Exceptional(unittest.TestCase):
    def test_mask_requires_provable_silence(self):
        b = [0]*e.length(3)
        # Direct negative input in row one. Row two subtracts it and also
        # receives a link from an unreachable row with a self-connection.
        b[9] = 1
        b[10] = b[22] = b[29] = -1
        b[31], b[33] = 1, -1
        state = [0, -30, -1]
        self.assertEqual(e.screens(b, state), (0, 4))
        with self.assertRaisesRegex(ValueError, 'unreachable'):
            e.screens(b, [1, -30, -1])
        # A currently zero input-bearing row is still reachable.
        b[0] = 1
        self.assertEqual(e.screens(b, state), (0, 0))
        b[0] = b[31] = 0
        self.assertEqual(e.screens(b, state), (4, 0))
        b[19] = 1
        self.assertEqual(e.screens(b, state), (0, 4))
        b[35] = -1
        self.assertEqual(e.screens(b, state), (0, 0))

    def test_selected_copies(self):
        dev, rows, cases = e.verify(e.r.HERE/'data/exceptional')
        self.assertEqual(len(cases), 76)
        x = dev[-1]
        self.assertEqual((x['active'], x['wide'], x['masked'], x['both']), (512, 32, 116, 0))
        self.assertEqual((cases[0]['active'], cases[0]['masked']), (485, 485))
        altered = deepcopy(rows)
        altered[1]['origins'] = 1025
        with self.assertRaisesRegex(ValueError, 'inheritance'):
            e.validate(dev, altered, cases)
        altered = deepcopy(rows)
        endpoint = next(x for x in altered if x['t'] == e.p.END)
        endpoint['from_masked'] -= 1
        with self.assertRaisesRegex(ValueError, 'strand ancestry'):
            e.validate(dev, altered, cases)
        with self.assertRaisesRegex(ValueError, 'factual score drift'):
            e.check_case(dict(cases[1], altered=1), cases[0])
        with self.assertRaisesRegex(ValueError, 'unchanged actions'):
            e.check_case(dict(cases[1], sha256='0'*64), cases[0])
