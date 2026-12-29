"""Checks on lifetime lengths and adjacent occupied episodes."""
from types import SimpleNamespace
from unittest import TestCase

from . import run as r


def event(uid, delay, act=0, alt=5, child=0, first=2):
    return SimpleNamespace(uid=uid, choice=delay+first+1, start=first, act=act, alt=alt,
                           tick=20*uid, child=child, shadow=0)


class Episodes(TestCase):
    def setUp(self):
        self.record = SimpleNamespace(intervals={1:(10,20), 2:(21,40), 3:(23,41), 4:(51,65)})
        self.parts = [(10,20,{1:True}), (21,41,{2:True,3:False}), (51,65,{4:True})]

    def test_inclusive_final_action(self):
        self.assertEqual(r.length((10,20)), 10)
        self.assertEqual(r.length((r.h.STOP-8,r.h.STOP+1)), 8)
        self.assertEqual(r.length((r.h.STOP,r.h.STOP+1)), 0)

    def test_adjacent_only(self):
        rows = [event(1,7), event(4,8)]
        score = r.count(self.record, [self.parts], rows, 6)
        self.assertEqual(score['counts']['both']['gaps'], 0)
        self.assertEqual(score['counts']['opportunity']['gaps'], 2)
        self.assertIsNone(score['max_shared_delay'])

    def test_repeated_edits_first_birth_and_winner(self):
        rows = [event(1,7,child=5), event(1,6,child=5,first=3),
                event(3,8), event(4,9,act=5,alt=0)]
        result = r.count(self.record, [self.parts], rows, 6)
        self.assertEqual(result['counts']['both'], dict(types=1, gaps=2))
        self.assertEqual(result['counts']['same_transition']['gaps'], 1)
        self.assertEqual(result['counts']['both_first_birth_after']['gaps'], 1)
        self.assertEqual(result['counts']['both_with_parent_effect']['gaps'], 1)
        self.assertEqual(result['both_side_decisions'], 3)
        self.assertEqual(result['max_shared_delay'], 8)
        self.assertEqual(result['max_gap_if_both'], 10)

    def test_timing_and_absent_entry_history(self):
        parts = [(1,10,{}), (51,65,{4:True})]
        result = r.count(self.record, [parts], [event(4,10)], 6)
        self.assertEqual(result['counts']['opportunity']['gaps'], 0)
        self.assertEqual(result['post_gap_decisions'], 1)
        with self.assertRaises(ValueError):
            r.count(self.record, [parts], [event(4,12)], 12)
