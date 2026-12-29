import unittest

from . import run

EMPTY = ('s', 's')
GATHER = 's4333333433'
SELF = 's4333333432'


class Pairing(unittest.TestCase):
    def test_choice_order_and_old_state(self):
        # A negative diagonal cancels the second equal reading. A tie favors rest.
        trace = [(0, 30, [0]*7), (5, 30, [0]*7), (0, 30, [0]*7)]
        self.assertEqual(run.replay(('s', SELF), trace), 0)
        self.assertEqual(run.replay(('s', GATHER), trace), 3)
        self.assertEqual(run.replay(EMPTY, trace), 2)
        self.assertEqual(run.replay(EMPTY, []), 0)
        with self.assertRaises(ValueError):
            run.decode(('s', 's4'))

    def test_parent_order_and_entry_absence(self):
        # Strand order is essential when a child becomes a parent.
        data = dict(entry=[[1, 's', GATHER], [2, SELF, 's']], last=[3, 4], first_child=3,
                    donors=[[3, 4], [6, 2]])
        counts, family = run.births(data)
        self.assertEqual(counts['births'], 2)
        self.assertEqual(family[3][0], (GATHER, SELF))
        self.assertEqual(family[4][0], (GATHER, 's'))
        self.assertEqual((counts['pair_diff'], counts['pair_absent'], counts['pair_both']), (1, 1, 1))
        for donors in ([[2, 3]], [[5, 8]]):
            with self.assertRaises(ValueError):
                run.births(dict(data, donors=donors))

    def test_later_of_two_first_failures(self):
        # Both parents supply a distinct active strand. The child combines them.
        # The negative self-link makes both active alternatives depart at
        # different times under a fixed ordinary rest advantage.
        trace = [(0, 30, [0]*7), (5, 30, [100]+[0]*6), (0, 30, [0]*7)]
        record = run.classify(7, ((GATHER, SELF), 2, (GATHER, GATHER), 4, ('s', SELF)), trace, False)
        self.assertEqual((record['first_a'], record['first_b'], record['first_neither']), (3, 2, 3))
        with self.assertRaises(ValueError):
            run.classify(7, (EMPTY, 2, EMPTY, 4, EMPTY), trace, False)

    def test_saved_records(self):
        result = run.verify()['endpoint']
        self.assertEqual(result['all'], dict(exposed=485, both=290, one=136, neither=59))
        self.assertEqual(result['unexposed'], 2)
        self.assertEqual(result['no_entry']['1']['neither'], 4)
        self.assertEqual((result['neither_by16'], result['exposed16']), (13, 446))
        self.assertEqual(result['equal_width']['1']['neither'], 30)
