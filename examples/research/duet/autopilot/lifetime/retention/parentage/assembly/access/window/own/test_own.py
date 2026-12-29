"""Small tests of edit positions, strictness, coalescence and delay accounting."""

from unittest import TestCase

from . import run


def step(value):
    return run.decisions.Step(0, value, (), (), ())


def hit(edit, choice, margin=1):
    return dict(edit=edit, choice=choice, gap=choice-edit-1, before=0, after=5,
                margin=margin, altered_margin=1)


class OwnTests(TestCase):
    def test_positions(self):
        trace = [step(x) for x in (1, 1, 32767, 0)]
        self.assertEqual(list(run.propose(trace, 'stale')), [(1, 1), (2, 1)])
        self.assertEqual(list(run.propose(trace, 'plus')), [(0, 2), (1, 2)])
        self.assertEqual(list(run.propose(trace, 'minus')), [(2, 32766)])

    def test_choice_deduplication(self):
        attempts = [(1, 'changed', hit(2, 10)), (2, 'changed', hit(3, 10, 0)),
                    (3, 'unchanged', None), (4, 'end', None), (5, 'merged', None)]
        result = run.summarize(10, 'stale', attempts)
        self.assertEqual(result['thresholds']['6'],
                         dict(eligible=2, changed=2, strict=1, decisions=1, strict_decisions=1))
        self.assertEqual(result['thresholds']['64']['eligible'], 0)
        self.assertEqual(result['longest']['gap'], 7)
        self.assertEqual((result['unchanged'], result['actual_ties']), (1, 1))

    def test_terminal_first_change(self):
        # One row tracking x - previous. Gather gets 96 for a positive value.
        pair = ('s4333333432', 's')
        base = (0, -1, -1, -1, -1, -96, -1)
        trace = [run.decisions.Step(0, 1, (0,), base, base),
                 run.decisions.Step(0, 1, (1,), base, (0, -1, -1, -1, -1, 0, -1)),
                 run.decisions.Step(0, 0, (0,), (0, -1, -1, -1, -1, -1, -1),
                                    (0, -1, -1, -1, -1, -1, -1))]
        result = run.member(1, pair, trace)
        self.assertEqual(result['ninth']['status'], 'short')
        self.assertEqual(result['tests']['stale']['unchanged'], 1)
        self.assertEqual(result['tests']['plus']['longest_strict']['first']['choice'], 3)
        self.assertEqual(result['tests']['plus']['longest_strict']['gap'], 0)
