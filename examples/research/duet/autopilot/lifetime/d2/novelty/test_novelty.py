"""Composition, exact novelty, coverage and unchanged fitted-model checks."""
import unittest

from . import run as r


class NoveltyTests(unittest.TestCase):
    def test_training_tapes(self):
        for cue, values in r.task.CUES.items():
            direct = [r.task.history(values, first, low, gap)+values[query]
                      for gap in (6, 7) for first, low, query in r.task.QUESTIONS]
            self.assertEqual(list(r.tapes(cue, 24, 72, 48)), direct)

    def test_every_changed_reading(self):
        for cue, values in r.task.CUES.items():
            for a, b, f in r.ARMS.values():
                expected = []
                for gap in (6, 7):
                    for first, low, query in r.task.QUESTIONS:
                        original = r.task.history(values, first, low, gap) + values[query]
                        remap = {24:a, 72:b, 48:f}
                        expected.append(tuple(remap.get(x, x) for x in original))
                self.assertEqual(list(r.tapes(cue, a, b, f)), expected)

    def test_partition(self):
        self.assertEqual(len(set(r.ARMS)), 8)
        self.assertNotIn((24, 72, 48), r.ARMS.values())
        self.assertEqual([len(r.SETS[k]) for k in ('cue_only','filler_only','combined')], [2,2,4])
        self.assertCountEqual(r.SETS['cue_only'] + r.SETS['filler_only'] + r.SETS['combined'],
                              r.SETS['changed128'])
        self.assertEqual(r.SETS['all160'], r.SETS['near32'] + r.SETS['changed128'])

    def test_exact_membership_and_repeat_weight(self):
        training = [(1, 0), (0, 3)]
        other = [(3, 0), (3, 0)]
        self.assertEqual(r.summarize(training, training, [True, False]), ('seen', (2,1,0,0)))
        self.assertEqual(r.summarize(training, other, [True, True]), ('new', (0,0,2,2)))
        self.assertEqual(r.summarize(training, other+training, [True, False, False, False]),
                         ('mixed', (2,0,2,1)))

    def test_conflict_across_tapes(self):
        pts = [(v,) for v in r.magnitude.LABEL]
        same = [(-v,) for v in r.magnitude.LABEL]
        table = r.Table()
        table.add_case('a', pts, same, [False]*16)
        with self.assertRaisesRegex(ValueError, 'opposed collision'):
            table.add_case('b', pts, same, [True]*16)
        table.add_case('a', pts, pts, [True]*16)
        table.add_case('c', pts, [(2*v,) for v in r.magnitude.LABEL], [True]*16)
        row = table.row('order', 'tree', 'timing')
        self.assertEqual([row[k] for k in ('fit','fit_origins','perfect','perfect_origins',
                                         'perfect_seen','perfect_new','collision_free')], [3,2,2,2,1,1,2])

    def test_previous_models_and_results(self):
        self.assertEqual(len(r.keys()), 96)
        for name, body in r.render(False).items():
            self.assertEqual(body, (r.HERE/name).read_bytes())


if __name__ == '__main__':
    unittest.main()
