import unittest

from . import run


class Persistence(unittest.TestCase):
    def test_strand_traversal_and_order(self):
        fst, snd = 's4333333433', 's4333333432'
        pairs, parents = run.ancestry(dict(entry=[[1, 's', fst], [2, snd, 's']],
                                          first_child=3, donors=[[3, 4], [6, 2]]))
        self.assertEqual(run.chain(pairs, parents, 8), [8, 6, 3])
        self.assertEqual(run.chain(pairs, parents, 9), [9, 2])
        for wrong in (4, 8):
            with self.assertRaises(ValueError):
                run.chain(pairs, {**parents, 6: wrong}, 8)

    def test_breaks_respect_selected_side(self):
        path = [10, 9, 7, 5, 3]
        flags = [True, True, False, True, False]
        self.assertEqual(run.runs(path, flags), dict(streak=1, oldest=4, runs=2, earlier=3))
        self.assertEqual(run.runs(path, [True]+[False]*4),
                         dict(streak=0, oldest=5, runs=1, earlier=0))
        with self.assertRaises(ValueError):
            run.runs(path, [True]*5)
        with self.assertRaises(ValueError):
            run.runs(path, [False]*5)
        donor = {5: 3, 7: 5, 9: 7, 10: 9, 11: 2}
        by_uid = {5: True, 4: True, 3: False, 2: True}
        self.assertEqual(run.forward(donor, by_uid, 5), [(4, 2, 2, 3), (1, 1, 1, 2)])

    def test_historical_recount(self):
        result = run.verify()
        self.assertEqual((result['cases'], result['paths']), (11, 22))
        for key in ('pair', 'choice'):
            self.assertEqual(result[key], dict(at_least_one=7, at_least_two=4, longest=8,
                                               median=1, interrupted=9))
