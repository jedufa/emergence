"""Regression cases for loss of distinctions, margins and roster accounting."""
from types import SimpleNamespace
import unittest

from . import run, stages as s

BASE = (0, -50, -50, -50, -50, 0, -50)


def answer(z, scores):
    return scores.index(max(scores)), (z,), scores


def score(z):
    return (*BASE[:5], z, BASE[-1])


def positive():
    # Deliberately constructed intermediate states for the classifier, not an evolved controller.
    values = tuple(1 if t else -1 for t in s.task.TARGETS)
    states = [[(i,) for i in range(4)] for _ in range(14)]
    mid = [(x,) for x in values]
    return SimpleNamespace(base=BASE, sense=(1,)), states, mid, [answer(z, score(z)) for z in values]


class PathTests(unittest.TestCase):
    def test_strict_example_and_early_information_recovery(self):
        model, states, mid, answers = positive()
        states[2] = states[3] = [(0,)]*4
        flags, reason, seen = s.classify(model, states, mid, answers)
        self.assertTrue(all(flags.values()))
        self.assertEqual((s.failure(flags), reason), ('pass', 'pass'))
        self.assertEqual((seen['cue_2'], seen['outcome_3'], seen['cue_6'], seen['outcome_7']),
                         (0, 0, 2, 2))

    def test_axis_and_gap_collisions(self):
        _, states, mid, _ = positive()
        for index, vector, reason in [(6, [1, 2, 1, 2], 'cue_6'), (7, [1, 1, 2, 2], 'outcome_7'),
                                      (7, [1, 2, 1, 2], 'cue_7'), (7, [0]*4, 'both_7'),
                                      (8, [0]*4, 'neutral_1'), (13, [1, 2, 1, 2], 'neutral_6')]:
            copy = list(states)
            copy[index] = vector
            self.assertEqual(s.full(True, copy, mid, (), (), (), ()), reason)
        mid[0] = mid[2]
        self.assertEqual(s.full(True, states, mid, (), (), (), ()), 'query_1')

    def test_opposed_final_collisions_include_diagonals(self):
        # Complementing all three coordinates also reverses the required answer.
        self.assertIn((0, 7), s.OPPOSED)
        _, states, mid, _ = positive()
        final = list(range(8))
        final[0] = final[7]
        self.assertEqual(s.full(True, states, mid, final, (), (), ()), 'query_2')

    def test_global_shift_and_hidden_signs(self):
        m, states, mid, answers = positive()
        answers = [answer(1 if t else -1, tuple(z+t for z in BASE)) for t in s.task.TARGETS]
        flags, reason, _ = s.classify(m, states, mid, answers)
        self.assertEqual((s.failure(flags), reason), ('relative_votes', 'relative_votes'))
        answers = [answer(t+1, BASE) for t in s.task.TARGETS]
        flags, reason, _ = s.classify(m, states, mid, answers)
        self.assertEqual((s.failure(flags), reason), ('signs', 'signs'))

    def test_full_threshold_and_other_actions(self):
        raw = [score(1 if t == 5 else -1) for t in s.task.TARGETS]
        contrast = [s.votes(row, BASE) for row in raw]
        self.assertEqual(s.threshold(contrast, raw), 'pass')
        self.assertEqual(s.threshold(contrast[::-1], raw), 'inseparable')
        for bias, reason in [(1, 'offset_tie'), (-2, 'offset_loss')]:
            self.assertEqual(s.threshold(contrast, [score(row[5]+bias) for row in raw]), reason)
        for rival, reason in [(0, 'competitor_tie'), (1, 'competitor_loss')]:
            displaced = [(row[0], rival, *row[2:]) for row in raw]
            self.assertEqual(s.threshold(contrast, displaced), reason)

    def test_direction_is_within_gap(self):
        m, states, mid, _ = positive()
        for z, direction in [(1, 'strict_to_rest'), (-1, 'strict_to_gather')]:
            values = [z, z, -z, -z]*2
            answers = [answer(v, score(v)) for v in values]
            flags, _, _ = s.classify(m, states, mid, answers)
            self.assertTrue(flags[direction])
            self.assertEqual(s.failure(flags), 'both_directions')

    def test_tied_winner_is_not_a_strict_switch(self):
        m, states, mid, _ = positive()
        answers = [answer(1 if t else -1, score(int(bool(t)))) for t in s.task.TARGETS]
        flags, reason, _ = s.classify(m, states, mid, answers)
        self.assertEqual((s.failure(flags), reason), ('strict_change', 'offset_tie'))

    def test_one_actual_arithmetic_fixture(self):
        cap = dict(agent='1', actual='5', factual_hidden='30', prefix='0',
                   oldest_first='0 0 0 0 0 0 30', first_strand='1 0 0 0 0 0 0 1 0 -1',
                   second_strand='', gain='96', native_scores='0 0 0 0 0 0 0')
        readers = run.source.readers(cap)
        for cues in run.task.CUES.values():
            states = run.histories(*readers, cues)
            for gap in (6, 7):
                cut = states[:8+gap]
                _, ordinary, reset = run.questions(*readers, cut, cues)
                self.assertEqual((ordinary, reset), run.source.replay(*readers, cues, gap))

    def test_public_tables(self):
        for name, body in run.render(False).items():
            self.assertEqual(body, (run.HERE/name).read_bytes())


if __name__ == '__main__':
    unittest.main()
