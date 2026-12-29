"""Small checks for terminal contributions, score shifts and update timing."""
import unittest

from . import diversity as d


class Diversity(unittest.TestCase):
    def test_common_offset(self):
        a = [(1, [(0, 1)], [1, 2, 3, 4, 5, 6, 7])]
        b = [(1, [(0, 1)], [0, 1, 2, 3, 4, 5, 6])]
        self.assertEqual(d.coefficients(a), d.coefficients(b))

    def test_attribution(self):
        rows = [(0, [], [0]*7)]*4 + [(0, [], [0]*5+[1, 0])]
        left = [0]+[-1]*6
        right = [0]+[-1]*4+[191, -1]
        self.assertEqual(d.terminal(rows, [0]*4+[-1], [0]*4+[1], left, right),
                         ((5,), True, True))
        with self.assertRaises(ValueError):
            d.terminal(rows, [0]*4+[-1], [0]*4+[-1], left, right)

    def test_ninth_input(self):
        # The tenth score compares the just updated state with a fixed offset.
        rows = [(1, [(0, -1)], [0]*5+[1, 0])]
        tape = [(0, 12, [2000]+[0]*6)]*8
        tape += [(0, 84, [2000]+[0]*6), (0, 1, [1]+[0]*6)]
        self.assertEqual(d.first(rows, tape, 84)[0], (10, 5, True))
