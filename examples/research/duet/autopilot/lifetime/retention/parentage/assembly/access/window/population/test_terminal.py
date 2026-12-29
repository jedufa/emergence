"""Tests for the exploratory positive-input certificate."""
from itertools import product
import unittest

from . import terminal as t

VOTE = (96, 0, 0, 0, 0, 0)


def example(link):
    rows = [(1, (0,), VOTE)]+[(0, (0,)*(i+1), VOTE) for i in range(1, 4)]
    return tuple(rows+[(-1, (link, 0, 0, 0, 0), VOTE)])


class TerminalTests(unittest.TestCase):
    def test_signed_changes_of_coordinates(self):
        x = ((1, (0,), VOTE),)
        y = ((-1, (0,), tuple(-v for v in VOTE)),)
        self.assertEqual(t.signed_permutations(x, y), (2, 1))
        self.assertEqual(t.signed_permutations(example(0), example(-1)), (3840, 0))

    def test_synchronous_opposites(self):
        self.assertEqual(t.synchrony(example(0)), (1, 0, 0, 0, -1))
        self.assertEqual(t.synchrony(example(-1)), (1, 0, 0, 0, -2))

    def test_boundaries_and_sign(self):
        a, b = example(0), example(-1)
        self.assertTrue(t.certificate(a, b))
        with self.assertRaisesRegex(ValueError, 'terminal equation'):
            t.certificate(a, example(1))
        for old, e in product((0, 1, 1023), (0, 1, 1023, 5000)):
            h = (old, 0, 0, 0, 0)
            x, y = [t.r.richer.extend(rows, h, e) for rows in (a, b)]
            self.assertEqual(t.r.richer.motor(a, x) == t.r.richer.motor(b, y), bool(e or not old))

    def test_rule_out_hidden_dependency(self):
        a, b = example(0), example(-1)
        for sensor, links, message in [(1, (1,), 'first row'), (1, (0, 0, 0, 0, 1), 'outgoing')]:
            bad = ((sensor, links, VOTE),)
            with self.assertRaisesRegex(ValueError, message):
                t.certificate(bad+a[1:], bad+b[1:])


if __name__ == '__main__':
    unittest.main()
