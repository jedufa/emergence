"""Small exact controls for the fourth-row time response and scoring."""
from unittest import TestCase
from . import impulse as i


class ImpulseTest(TestCase):
    def test_linear_history(self):
        history = [30, 60, 33, 72, 81, 77]*3
        actual = list(i.scalar(history))
        for index in range(len(history)):
            for s in (-15, -3, 1, 23):
                copy = list(history)
                copy[index] += s
                for t, (a, b) in enumerate(zip(actual, i.scalar(copy), strict=True)):
                    self.assertEqual(b[3]-a[3], 0 if t < index else i.impulse(s, t-index))
                    if t-index >= 4:
                        self.assertEqual(b[5]-a[5], b[3]-a[3])

    def test_impulse_and_bounds(self):
        self.assertEqual([i.impulse(1,h) for h in range(7)], [-1,-2,5,-6,6,-6,6])
        self.assertEqual(i.impulse(-3,312), -18)
        self.assertGreater(max(abs(row[3]) for row in i.scalar([1,100]*10)), 1023)
        with self.assertRaises(ValueError):
            i.impulse(1, -1)

    def test_choice_classification(self):
        hit = dict(choice=9, before=0, after=5, margin=1, altered_margin=1)
        self.assertEqual(i.classify(0,5,None,9), 'unchanged')
        self.assertEqual(i.classify(0,5,hit,9), 'target')
        self.assertEqual(i.classify(0,4,hit,9), 'target_other')
        self.assertEqual(i.classify(0,5,hit,10), 'earlier')
        hit['margin'] = 0
        self.assertEqual(i.classify(0,5,hit,10), 'earlier_tie')
        self.assertEqual(i.classify(0,5,hit,9), 'target_tie')
