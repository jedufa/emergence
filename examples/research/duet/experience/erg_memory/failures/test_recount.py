"""Reproduce the contrasts, including zeros and the minority direction."""
import csv
import io
import unittest

if __package__:
    from . import recount as r
else:
    import recount as r


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = r.rebuild()
        cls.results = r.report(cls.blob)

    def test_denominators(self):
        d = self.results
        self.assertEqual((d['assignments'], d['entrants'], d['common_deaths']), (1024, 243, 229))
        for key, n in zip(r.PAIRS, [231, 229, 229]):
            groups = d['differences']['_minus_'.join(key)]
            self.assertEqual(groups['early']['count'], 781)
            self.assertEqual(groups['both_die']['count'], n)
            self.assertEqual(groups['early']['ticks']['total'], 0)
            self.assertEqual(groups['both_live']['ticks']['total'], 0)

    def test_direct_check(self):
        # Independent row matching using only the archived columns.
        arms = {}
        for row in csv.DictReader(io.StringIO(self.blob.decode())):
            if row['phase'] in r.original.run.FROZEN and int(row['entered']) > 0 and not int(row['end']):
                arms.setdefault(row['seed'], {})[row['phase']] = row
        common = [d for d in arms.values() if len(d) == 3]
        self.assertEqual(len(common), 229)
        for a, b in r.PAIRS:
            key = a + '_minus_' + b
            group = self.results['differences'][key]['all_three_die']
            for field in r.METRICS:
                series = [int(x[a][field])-int(x[b][field]) for x in common]
                leave = [sum(series[:i]+series[i+1:]) for i in range(len(series))]
                item = group[field]
                self.assertEqual(item['total'], sum(series))
                self.assertEqual(item['median'], sorted(series)[114])
                self.assertEqual(item['omit_one'], [min(leave), max(leave)])
                self.assertEqual(item['greater'], sum(v > 0 for v in series))
                self.assertEqual(item['equal'], series.count(0))

    def test_common_death_identity_and_exceptions(self):
        groups = [self.results['differences']['_minus_'.join(p)]['all_three_die'] for p in r.PAIRS]
        for field in r.METRICS:
            a, b, c = [g[field]['total'] for g in groups]
            self.assertEqual(a - b, c)
        self.assertEqual([x['ticks']['total'] for x in groups], [8565, 7455, 1110])
        self.assertEqual([x['births']['total'] for x in groups], [1916, 1979, -63])
        self.assertLess(groups[1]['births']['omit_one'][0], 0)
        self.assertEqual(groups[0]['ticks']['less'], 32)

    def test_bad_rows(self):
        with self.assertRaisesRegex(ValueError, 'origin or phase'):
            r.load(self.blob.replace(b',frozen,', b',third,', 1))
        with self.assertRaisesRegex(ValueError, 'inconsistent entry'):
            r.load(self.blob.replace(b',frozen,512,', b',frozen,511,', 1))

    def test_empty_and_tie(self):
        self.assertIsNone(r.stats([])['median'])
        self.assertIsNone(r.stats([])['omit_one'])
        self.assertEqual(r.stats([0])['omit_one'], [0, 0])
        self.assertEqual(r.stats([-1, 0, 4])['omit_one'], [-1, 4])


if __name__ == "__main__":
    unittest.main()
