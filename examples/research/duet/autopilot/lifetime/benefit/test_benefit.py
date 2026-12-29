"""Regression checks for the archived paired comparison."""
from collections import defaultdict
import csv
import io
import json
import unittest

from . import exposure, run


class BenefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = run.HERE.parent/'living'/'data'
        cls.origins, cls.copies = [run.decode((data/k).read_text(encoding='ascii'))
                                   for k in ('origins.csv', 'branches.csv')]

    def test_exact_aggregates_and_coverage(self):
        result = run.render()
        for name, body in result.items():
            self.assertEqual(body, (run.HERE/name).read_bytes())
        page = list(csv.DictReader(io.StringIO(result['paired.csv'].decode('ascii'))))
        self.assertEqual(len(page), 5*3*2*3*6)
        for row in page:
            self.assertEqual(sum(int(row[k]) for k in ('wins', 'losses', 'ties')), int(row['origins']))
        checks = json.loads(result['results.json'])['checks']
        self.assertTrue(checks['32']['more_ticks_without_fewer_survivors'])
        self.assertFalse(checks['abundant']['more_ticks_without_fewer_survivors'])
        self.assertFalse(checks['32']['positive_checks']['ticks']['both_polarities'])
        self.assertTrue(all(checks['32']['positive_checks']['correct'].values()))

    def test_polarities_cancel_within_origin(self):
        people = [dict(seed=s, uid=1, family='level', status='exposed', horizon=48) for s in (1, 2)]
        people.append(dict(seed=3, status='lost', family='level'))
        data = {}
        for seed in (1, 2):
            for sign in (-1, 1):
                for arm in ('switch', 'reset'):
                    delta = (sign if seed == 1 else 2) if arm == 'switch' else 0
                    data[seed, 1, '32', sign, arm] = dict(ticks=30+delta, deaths=1, correct1=0, correct2=0, net=0)
        first = next(run.rows(people, data))
        self.assertEqual([first[k] for k in ('origins', 'wins', 'ties', 'delta', 'omit_max')],
                         [3, 1, 2, 4, 0])

    def test_absence_and_terminal_death(self):
        absent = dict(seed=1, uid=2, status='entry_loss', horizon=48)
        present = dict(absent, status='exposed')
        def score(subject, ticks, deaths):
            data = {(1, 2, '32', 1, 'switch'): dict(ticks=ticks, deaths=deaths,
                                                      correct1=0, correct2=0, net=0)}
            return run.observe(subject, data, '32', 1, 'switch')
        self.assertFalse(any(score(absent, 0, 0).values()))
        self.assertEqual(score(present, 48, 1)['ticks'], 48)
        self.assertEqual(score(present, 48, 1)['alive'], 0)
        self.assertEqual(score(present, 48, 0)['alive'], 1)

    def test_invalid_ledger_and_sham(self):
        ix = next(i for i, r in enumerate(self.copies) if r['arm'] == 'sham' and r['live2'] > 0)
        for field, reason in [('net', 'energy ledger'), ('correct2', 'sham mismatch')]:
            data = list(self.copies)
            data[ix] = data[ix].copy()
            data[ix][field] = int(data[ix][field] == 0) if field == 'correct2' else data[ix][field]+1
            with self.assertRaisesRegex(ValueError, reason):
                run.index(self.origins, data)

    def test_missing_duplicate_or_wrong_uid(self):
        for copies in (self.copies[:-1], self.copies + self.copies[:1],
                       [dict(self.copies[0], uid=-1)] + self.copies[1:]):
            with self.assertRaisesRegex(ValueError, 'copy'):
                run.index(self.origins, copies)


class ExposureTests(unittest.TestCase):
    def test_all_permitted_counts(self):
        # Exhaust every binary hit sequence. The low m bits encode the first m decisions.
        possible = defaultdict(set)
        counts = []
        for n in range(17):
            counts.extend((n, k) for k in range(n+1))
            for sequence in range(1 << n):
                k = sequence.bit_count()
                for m in range(n+1):
                    possible[n, k, m].add((sequence & ((1 << m)-1)).bit_count())
        for (n, k, m), hits in possible.items():
            self.assertEqual(exposure.prefix(n, k, m), (min(hits), max(hits)))
        for n, k in counts:
            for r, h in counts:
                m = min(n, r)
                differences = {a-b for a in possible[n, k, m] for b in possible[r, h, m]}
                self.assertEqual(exposure.bounds(n, k, r, h), (m, min(differences), max(differences)))

    def test_equal_correctness_can_mask_unequal_exposure(self):
        left = dict(live1=16, live2=9, correct1=13, correct2=6)
        right = dict(live1=16, live2=9, correct1=11, correct2=8)
        out = exposure.compare(left, right, (1, 2))
        self.assertEqual((out['equal_pairs'], out['low'], out['high']), (1, 0, 0))
        left.update(live2=11)
        out = exposure.compare(left, right, (1, 2))
        self.assertEqual((out['equal_pairs'], out['low'], out['high']), (0, -2, 0))

    def test_exposure_table(self):
        raw = exposure.render()
        self.assertEqual(raw, (run.HERE/'exposure.csv').read_bytes())
        records = list(csv.DictReader(io.StringIO(raw.decode('ascii'))))
        self.assertEqual(len(records), 5*3*3*3)
        table = csv.DictReader(io.StringIO((run.HERE/'paired.csv').read_text(encoding='ascii')))
        fixed = {(r['stock'], r['family'], r['polarity'], r['measure']): r['delta']
                 for r in table if r['cohort'] == 'entrants'}
        for row in records:
            measure = 'correct' + ('' if row['window'] == 'both' else row['window'])
            self.assertEqual(row['delta'], fixed[row['stock'], row['family'], row['polarity'], measure])
            self.assertLessEqual(int(row['low']), int(row['high']))
            self.assertEqual(sum(int(row[k]) for k in ('wins', 'losses', 'ties', 'uncertain')),
                             int(row['entrants']))
        main = [(int(r['low']), int(r['high']), int(r['omit_one_low'])) for r in records
                if r['stock'] == '32' and r['family'] == 'all' and r['polarity'] == 'both']
        self.assertEqual(main, [(11, 37, 1), (11, 18, 3), (0, 19, -4)])


if __name__ == '__main__':
    unittest.main()
