"""Small discriminating checks on the archived reader and the two native fixtures."""
from copy import deepcopy
from itertools import combinations, product
import json
import unittest

from . import entry, fixture, live, orientation, span, strict, transplant


class ThresholdTests(unittest.TestCase):
    def test_tied_middle_and_competing_winner(self):
        base = [[0, -1, -1, -1, -1, x, -1] for x in (-16, 0, 16)]
        tied = entry.forks(base, [0]*7)
        self.assertEqual((tied['code'], tied['ties']), ('005', [False, True, False]))
        self.assertEqual(entry.forks(base, [0, 0, 0, 0, 0, 1, 0])['code'], '055')
        self.assertEqual(entry.forks(base, [0, 2, 0, 0, 0, 1, 0])['code'], '115')

    def test_strict_bound(self):
        self.assertEqual(span.screen(0, 1, 32), 'slope')
        self.assertEqual(span.screen(4, 0, 32), 'no_contrast')
        self.assertEqual(span.screen(3, 96, 32), 'step')
        self.assertEqual(span.screen(4, 96, 32), 'permitted')
        self.assertEqual(span.screen(4, 480, 32), 'step')

    def test_interior_search_against_all_four_level_tables(self):
        # A third action can spoil either anchor, or split the common middle.
        for x, y in product(product((0, 1, 5), repeat=4), repeat=2):
            valid = [(a, b, c) for a, b, c in combinations(range(4), 3)
                     if x[a] == y[a] == 0 and {x[b], y[b]} == {0, 5} and x[c] == y[c] == 5]
            for fixed in (True, False):
                expected = [v for v in valid if not fixed or v[0] == 0 and v[2] == 3]
                found = span.witness([x, y], (0, 1), fixed_anchors=fixed)
                self.assertEqual(bool(found), bool(expected))
                if found:
                    self.assertIn(tuple(c+16 for c in found['levels']), expected)

    def test_mirrored_common_cues(self):
        a, b = [1]*144, [1]*144
        for position, left, right in ((2, 5, 5), (72, 0, 5), (100, 0, 0)):
            a[position], b[position] = left, right
        self.assertFalse(orientation.shifted({0: a, 1: b}, (0, 1), 1))
        hit = orientation.shifted({0: a, 1: b}, (0, 1), -1)
        self.assertEqual(hit, dict(levels=[84, 56, -14], rest=0, gather=1))


class CalibrationTests(unittest.TestCase):
    def test_schedule(self):
        self.assertTrue(set(live.DEVELOPMENT).isdisjoint(live.INDICES))
        for index in (*live.DEVELOPMENT, *live.INDICES):
            first, second, offers = plan = fixture.schedule(index)
            self.assertEqual(plan, fixture.schedule(index))
            self.assertTrue({first, second} < {24, 30, 36})
            self.assertNotEqual(first, second)
            self.assertEqual(len(offers), first+second+24)
            self.assertEqual([len(x) for x in live.windows(plan)], [16, 16])
            for i in range(0, len(offers), 6):
                packet = offers[i:i+6]
                self.assertEqual(sorted(c for c, _ in packet), [-1, 0, 0, 0, 0, 1])
                self.assertEqual(sum(v for c, v in packet if not c), 0)

    def test_missing_and_terminal_feedback(self):
        terminal = dict(action=5, intake=-7, alive=0, correct=0)
        obs = live.observation([terminal], range(16))
        self.assertEqual((obs['gather'], obs['live'], obs['missing']), (1, 1, 15))
        self.assertEqual((obs['bad'], obs['first_absent'], obs['correct']), (0, 1, 0))
        self.assertEqual(live.observation([], range(16))['absent'], 1)
        with self.assertRaisesRegex(ValueError, 'early divergence'):
            live.first_split([terminal], [dict(terminal, action=0, intake=0)])

    def test_summary_and_wrong_tape(self):
        self.assertFalse(live.verify(development=True)['stronger_target'])
        data = live.verify()
        self.assertEqual([v['two'] for v in data['margins']], [121, 91])
        self.assertFalse(data['stronger_target'])
        self.assertEqual(data['windows']['five'], data['windows']['sham'])
        self.assertEqual([x['correct'] for x in data['windows']['irrelevant']], [1600]*2)
        self.assertEqual([x['missing'] for x in data['windows']['gather']], [976]*2)
        self.assertEqual(sum(x['live'] for x in data['per_stock'].values()), 147072)
        log = json.loads((fixture.HERE/'development.json').read_bytes())
        log['tape'][0][0] = 2
        with self.assertRaisesRegex(ValueError, 'bad bill'):
            live.report(log, live.DEVELOPMENT)


class TransplantTests(unittest.TestCase):
    def test_selected_pairs_and_tampered_paths(self):
        receipt = json.loads((entry.HERE/'transfer.json').read_bytes())
        chosen = [(rec, cap) for rec, cap in orientation.entries() if rec['seed'] in transplant.DONORS]
        self.assertEqual(len(chosen), 2)
        for rec, cap in chosen:
            uid = rec['person']['uid']
            paths = receipt['paths'][str(rec['seed'])]
            actual = transplant.audit(paths, rec, cap)
            self.assertIn(actual, receipt['summary'])
            self.assertEqual(actual['thresholds'], [])
            if uid == 170009:
                self.assertFalse(actual['exposed'])
                self.assertNotIn('winners', actual)
                self.assertEqual(paths['train0'][1][4], 992)
                invalid = deepcopy(paths)
                invalid['query0'][0][3] = 0
                with self.assertRaisesRegex(ValueError, 'identity or state'):
                    transplant.audit(invalid, rec, cap)
                continue
            self.assertEqual(uid, 167386)
            self.assertTrue(actual['exposed'])
            self.assertEqual(actual['winners'], [[0, 0, 5, 0], [5, 5, 0, 0]])
            # Identity, intake, private state, scores, intact/sham/exchange/silent.
            for key, step, field in [('train0', 0, 1), ('train1', 1, 12), ('query0', 5, 18),
                                     ('query1', 6, 8), ('query0', 7, 18), ('query1', 8, -1)]:
                with self.subTest(key=key, step=step, field=field):
                    bad = deepcopy(paths)
                    bad[key][step][field] += 1
                    with self.assertRaises(ValueError):
                        transplant.audit(bad, rec, cap)

            counts, first = strict.scan(paths, rec['person'])
            self.assertEqual(sum(r['hits'] for r in counts), 135)
            self.assertEqual(sum(r['strict'] for r in counts), 132)
            self.assertEqual((first['stock'], first['cue']), (8, 56))
            strict_log = json.loads((entry.HERE/'strict.json').read_bytes())
            self.assertEqual(strict.audit(strict_log['rows'], paths, rec, cap, first),
                             strict_log['result'])
            tied = [paths[f'query{i}'][5:] for i in (0, 1)]
            with self.assertRaises(ValueError):
                strict.audit(tied, paths, rec, cap, first)
