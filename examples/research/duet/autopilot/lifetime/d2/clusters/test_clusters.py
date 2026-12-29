"""Cross-check live mass, deaths and exact complete pair enumeration."""
from collections import Counter
import itertools
import json
from math import comb
import unittest

from . import masks as m, run


class MaskTests(unittest.TestCase):
    def test_short_expansion(self):
        cues = [1, -1, 1, 1, 1, -1]
        tables = m.n.selection()
        for arm, (w, c), first, energy in itertools.product(
                ('k1', 'k2'), ((1, None), (2, None), (1, 2), (2, 1)), (-1, 1), (6, 40)):
            person = dict(energy=energy, age=2, lifespan=10, uptake=6)
            costs = {i: (int(i == 2), 5, 5) for i in range(len(cues))}
            expected = Counter()
            for flips in itertools.product((0, 1), repeat=len(cues) // w):
                if c is not None and sum(flips) != c:
                    continue
                weight = 7**flips.count(0) if c is None else 1
                offers = [(x, flips[i // w], 0) for i, x in enumerate(cues)]
                path = m.l.play(person, costs, offers, first, arm, tables)
                expected['den'] += weight
                expected['deaths'] += weight * int(not path[-1]['alive'])
                expected['net'] += weight * (path[-1]['after'] - energy)
                for i, step in enumerate(path):
                    side = 'second_' if i % 2 else 'first_'
                    gather = step['action'] == 5
                    hit = int(gather == step['good'])
                    if w == 2 and i % 2 and path[i - 1]['action']:
                        expected['probes'] += weight
                        expected['followed'] += hit * weight
                    expected[side+'net'] += weight * (step['after'] - step['before'])
                    expected[side+'gathers'] += weight * gather
                    expected[side+'live'] += weight
                    expected[side+'latent'] += weight * int(gather == step['latent'])
                    expected[side+'realized'] += weight * hit
            self.assertEqual(expected, m.solve(person, costs, cues, first, tables[arm], w, c))

    def test_no_revival(self):
        body = dict(energy=1, age=2, lifespan=4, uptake=6)
        for width, count in ((1, 8), (2, 4), (1, None), (2, None)):
            r = m.solve(body, {i: (0, 0, 0) for i in range(60)}, [-1]*60,
                        1, [1, 1], width, count)
            self.assertEqual((r['deaths'], r['first_live'], r['second_live']), (r['den'], r['den'], 0))

    def test_record(self):
        data = json.loads((m.HERE / 'results.json').read_text())
        for name, (width, c) in m.LAWS.items():
            n = 60 // width
            for arm, row in data[name].items():
                den = 64 * (8**n if c is None else comb(n, c))
                self.assertEqual(den, row['den'])
                self.assertEqual(row['net'], row['first_net'] + row['second_net'])
                self.assertEqual(row['net'], sum(row['nets_by_tape']))
                if width == 2:
                    self.assertGreater(row['probes'], 0)
                    self.assertEqual(arm == 'k1', row['followed'] == row['probes'])
        margins = run.margins(data)
        self.assertLess(margins['paired'], margins['independent'])
        self.assertLess(margins['four_pairs'], margins['eight'])

    def test_invalid_assignments(self):
        for inputs in ((61, 2, 1), (60, 2, 31), (60, 0, 1), (60, 1, -1)):
            with self.assertRaises(ValueError):
                m.paths(*inputs)
