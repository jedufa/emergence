"""Detached checks on the blind search and held-out probes."""
import json
import unittest

from . import run as r
from ..represent.circuit import ORDER


class TestSearch(unittest.TestCase):
    def test_control(self):
        for gap in (6, 7):
            self.assertEqual(r.play(ORDER, 'order', gap, dense=True)[0], 8)
            self.assertEqual(r.play(ORDER, 'order', gap, reset=True)[0], 4)
        self.assertEqual(r.play(ORDER, 'order', 6, delta=35)[0], 4)

    def test_restarts(self):
        raw = (r.HERE/'trials.tsv').read_text()
        self.assertEqual(len(list(r.parse(raw))), 384)
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            list(r.parse(raw.replace('32768', '32769', 1)))

    def test_oracle(self):
        # The first motor must satisfy its 16 oriented sign constraints.
        rows = json.loads((r.HERE/'results.json').read_text())['order']['winners']
        for row in rows:
            net = r.circuit(row['links'], row['motor'])
            self.assertEqual(list(net.vote), row['votes'])
            for gap in r.p.GAPS:
                correct, _, margin = r.play(net, 'order', gap, dense=True)
                self.assertEqual(correct, 8)
                self.assertGreater(margin, 0)
                feedforward = r.circuit(row['links'], row['motor'], False)
                self.assertLessEqual(r.play(feedforward, 'order', gap)[0], 4)

    def test_stability(self):
        rows = json.loads((r.HERE/'results.json').read_text())['order']['winners']
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({x['seed'] for x in rows}), 22)
        self.assertEqual(max(len(x['stable']) for x in rows), 6)
        self.assertEqual(sum({5, 8} <= set(x['gaps']) for x in rows), 1)


if __name__ == '__main__':
    unittest.main()
