"""Mechanism and timing checks for the W32 single-scent example."""
from types import SimpleNamespace
import unittest

from . import payment as p


class PaymentTests(unittest.TestCase):
    def test_saturation_changes_the_future_without_changing_the_payment(self):
        left = p.offer((28, -1023), 24, 0)
        right = p.offer((28, -1023), 40, 0)
        self.assertEqual((left, right), ((0, (-60, 935)), (0, (-44, 951))))
        for i in range(13):
            target = 5 if i % 2 == 0 else 0
            left, right = (p.offer(state, 24, target) for _, state in (left, right))
            self.assertEqual(left[0], right[0])
        self.assertEqual((left[1], right[1]), ((12, 1), (12, -15)))
        self.assertEqual([p.offer(state, 24, 0)[0] for _, state in (left, right)], [5, 0])

    def test_threshold_is_sensitive_only_on_a_positive_neutral_start(self):
        for state, expected in (((0, 132), [0, 0, 5, 5]), ((0, -132), [0]*4),
                                ((-60, 935), [0]*4), ((12, 1), [5]*4)):
            self.assertEqual([p.offer(state, x, 0)[0] for x in p.SCENTS], expected)
        with self.assertRaisesRegex(ValueError, 'alphabet'):
            p.offer((0, 132), 48, 0)

    def test_partition_separates_shortest_delay_from_equivalence(self):
        actions = {i: ((5 if i == 2 else 0),)*8 for i in range(4)}
        edges = {0: (2,)*8, 1: (1,)*8, 2: (2,)*8, 3: (1,)*8}
        # Use state tuples to match the public witness shape.
        actions = {(k,): row for k, row in actions.items()}
        edges = {(k,): tuple((n,) for n in row) for k, row in edges.items()}
        levels = p._levels(actions, edges)
        self.assertEqual(p._delay(levels, (2,), (1,)), 1)
        self.assertEqual(p._suffix(actions, edges, levels, (0,), (1,))['word'], '00')
        self.assertIsNone(p._delay(levels, (1,), (3,)))
        with self.assertRaisesRegex(ValueError, 'equivalent'):
            p._suffix(actions, edges, levels, (1,), (3,))

    def test_candidate_agreement_cannot_replace_the_raw_check(self):
        # Both derived rules agree. The synthetic raw controller always clears memory.
        case = ([[0]*(i+2) for i in range(6)], [[0]*7 for _ in range(6)], [0]*7,
                [p.lift((0, -420))]*4, [(x, x) for x in p.SCENTS])
        rule = SimpleNamespace(case=case, coordinates=(2, 4), project=lambda h: (h[2], h[4]),
                               offer=lambda state, cue, target: p.offer(state, p.SCENTS[cue], target))
        with self.assertRaisesRegex(ValueError, 'six-row transition mismatch'):
            p._graph(rule)
