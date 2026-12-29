"""Chronology, attribution and archival checks without a native simulation."""
from collections import Counter
import itertools
import unittest

from . import chronology as c, run


def step(t, action=0):
    return dict(tick=t, uid=1, age=20+t, site=0, destination=0, move=0, before=12, after=12,
                good=1, cue=1, stock=32, fee=0, health=90, remaining=90, alive=1,
                terrain=0, intake=0, action=action, features=[0]*16)


class ChronologyTests(unittest.TestCase):
    def test_intervals(self):
        parts = [c.window(t, 24, 56) for t in range(72)]
        self.assertEqual(parts, ['initial']*24+['1']*16+['gap']*16+['2']*16)
        with self.assertRaisesRegex(ValueError, 'schedule'):
            c.window(72, 24, 56)

    def test_later_physical_difference_and_unshared_tail(self):
        prefix = [step(t) for t in range(16)]
        x = prefix+[step(16, 5), dict(step(17, 0), before=18, health=85), step(18, 5)]
        y = prefix+[step(16, 2), dict(step(17, 2), alive=0)]
        result = list(c.events(x, y, 16, 48, 16))
        self.assertEqual(result[-3:], [('1', 'boundary', 1, 2, 5),
                                       ('1', 'later', 1, 2, 0),
                                       ('1', 'switch_only', 1, -1, 5)])
        reverse = list(c.events(y, x, 16, 48, 16))
        self.assertEqual(reverse[-1], ('1', 'reset_only', 1, 5, -1))

    def test_first_disagreement_outside_the_scoring_windows(self):
        prefix = [step(t) for t in range(33)]
        x, y = prefix+[step(33, 2)], prefix+[step(33, 4)]
        self.assertEqual(list(c.events(x, y, 16, 48, 33))[-1], ('gap', 'first', 1, 4, 2))
        with self.assertRaisesRegex(ValueError, 'time'):
            list(c.events(x, y, 16, 48, None))

    def test_reject_early_drift(self):
        x = [step(t) for t in range(17)]
        for field, value in [('site', 3), ('features', [1]*16), ('fee', 1), ('health', 45)]:
            y = x[:-1]+[dict(step(16, 5), **{field: value})]
            with self.assertRaisesRegex(ValueError, 'physical drift'):
                list(c.events(x, y, 16, 48, 16))
        with self.assertRaisesRegex(ValueError, 'unequal lengths'):
            list(c.events(x, x[:-1], 16, 48, None))
        with self.assertRaisesRegex(ValueError, 'consequence'):
            list(c.events(x, x[:-1]+[dict(step(16), remaining=0)], 16, 48, None))

    def test_every_action_pair(self):
        for r, s, good in itertools.product(range(7), range(7), (0, 1)):
            values = Counter()
            run.increment(values, 'later', good, r, s, 1)
            expected = int(s == good*5)-int(r == good*5)
            row = run.metrics(values, Counter([expected]))
            self.assertEqual(row['later_net'], expected)
            self.assertEqual(row['move_net'], int(1 <= r <= 4 and s == good*5)
                             - int(1 <= s <= 4 and r == good*5))
            self.assertEqual(row['later_miss'], int(expected == 0 and r != s))

    def test_signed_attribution_and_ties(self):
        values = Counter()
        for event in [('first', 1, 1, 5, 4), ('later', 0, 0, 5, 2), ('later', 0, 5, 6, 1),
                      ('switch_only', 0, -1, 0, 1), ('reset_only', 1, 5, -1, 3)]:
            run.increment(values, *event)
        row = run.metrics(values, Counter([4, -2, 0, 0]))
        self.assertEqual([row[k] for k in ('move_net', 'food_net', 'later_miss', 'shared_delta',
                                           'delta', 'ties', 'omit_max')], [4, -2, 1, 2, 0, 2, -2])
        with self.assertRaisesRegex(ValueError, 'net disagreement'):
            run.metrics(values, Counter([4, -1, 0, 0]))

    def test_public_reproduction(self):
        for name, body in run.render().items():
            self.assertEqual(body, (run.HERE/name).read_bytes())


if __name__ == '__main__':
    unittest.main()
