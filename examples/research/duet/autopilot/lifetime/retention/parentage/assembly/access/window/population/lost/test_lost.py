"""Public aggregate identities and synthetic extinction histories."""
import csv
import json
import unittest

from . import run as r


class Timing(unittest.TestCase):
    def setUp(self):
        self.s = r.START
        self.end = self.s+5
        self.archive = dict(entry=[[1, 'a', 'a'], [2, 'b', 'b']], first_child=3,
                            donors=[[2, 4], [4, 2], [2, 4]], last=[1, 2, 5])
        self.births = b''.join(r.native.n.PARENTS.pack(self.s+t, 2, uid, a, b)
                              for t, uid, a, b in [(1, 3, 1, 2), (2, 4, 2, 1), (4, 5, 1, 2)])
        self.exits = ''.join(f'{self.s+i} {line}\n' for i, line in enumerate(
            ('2 0', '3 0', '3 3 1', '2 4 0', '3 0', '0 1 2 5 0'))).encode()

    def test_return_and_immediate_replacement(self):
        pairs, lives, transitions = r.clock(self.archive, self.end, self.exits, self.births)
        exact = {u: tuple(sorted(p)) for u, p in pairs.items()}
        panel = {u: 0 for u in pairs}  # Every pair supplies the same entry response.
        record = r.h.Record(self.archive, pairs, lives, transitions, exact, panel)
        counts, _ = r.h.verify(record, exact)
        self.assertEqual(counts[('a', 'b')], [(self.s+1, self.s+3), (self.s+4, self.end)])
        new = r.summarize(counts, True)
        self.assertEqual((new['returning'], new['events'], new['max_gap']), (1, 1, 1))
        motor, _ = r.h.verify(record, panel)
        self.assertEqual(r.summarize(motor, True)['types'], 0)
        self.assertEqual(r.summarize(motor, False)['returning'], 0)

    def test_invalid_last_cohort_and_clock(self):
        with self.assertRaisesRegex(ValueError, 'last living'):
            r.clock(dict(self.archive, last=[1, 2, 4]), self.end, self.exits, self.births)
        with self.assertRaisesRegex(ValueError, 'birth count'):
            r.clock(self.archive, self.end, self.exits, self.births[:-1])
        with self.assertRaisesRegex(ValueError, 'elapsed boundaries'):
            r.clock(self.archive, self.end+1, self.exits, self.births)

    def test_thresholds(self):
        gaps = r.summarize({0: [(self.s, self.s+1), (self.s+57, self.s+58),
                                (self.s+363, self.s+364)]}, False)
        self.assertEqual((gaps['events_56'], gaps['types_56'], gaps['events_305']), (2, 1, 1))
        self.assertEqual((gaps['events'], gaps['returning'], gaps['max_gap']), (2, 1, 305))
        with self.assertRaisesRegex(ValueError, 'incomplete extinct'):
            r.aggregate([])


class Aggregates(unittest.TestCase):
    def test_denominators(self):
        data = json.loads((r.HERE/'results.json').read_bytes())
        self.assertEqual(r.native.digest(r.native.PLAN.read_bytes()), data['plan_sha256'])
        self.assertEqual((data['worlds'], data['before_entry'], data['full_survivor']), (15, 1, 1))
        self.assertEqual((data['births'], data['deaths'], data['entry']), (5092, 12772, 7680))
        self.assertEqual(data['boundaries'], data['challenge_ticks'] + data['worlds'])
        overlap = data['new_overlap']
        self.assertEqual(sum(overlap.values()), data['worlds'])
        for key in ('pairs', 'panel'):
            count = data[key]['new']['worlds_returning']
            self.assertEqual(count, overlap['both'] + overlap[key+'_only'])
            self.assertEqual(data['predictions'][key], count > 0)
            for row in data[key].values():
                self.assertLessEqual(row['returning'], row['types'])
                self.assertLessEqual(row['returning'], row['events'])
                self.assertLessEqual(row['events_305'], row['events_56'])
                self.assertLessEqual(row['events_56'], row['events'])

    def test_independent_birth_table(self):
        data = json.loads((r.HERE/'results.json').read_bytes())
        table = r.native.source.DATA/'worlds.csv'
        with table.open() as stream:
            rows = [row for row in csv.DictReader(stream)
                    if row['cohort'] == 'births' and row['survived'] == '0']
        self.assertEqual(len(rows), 16)  # Includes the zero-birth pre-entry loss.
        self.assertEqual(sum(int(row['members']) for row in rows), data['births'])
        for key, field in [('pairs', 'new_pairs'), ('panel', 'new_responses')]:
            counts = [int(row[field]) for row in rows]
            self.assertEqual(sum(counts), data[key]['new']['types'])
            self.assertEqual(counts.count(0)-1, data[key]['new']['worlds_without_types'])

    def test_return_results(self):
        data = json.loads((r.HERE/'results.json').read_bytes())
        self.assertEqual(data['new_overlap'],
                         dict(both=12, pairs_only=3, panel_only=0, neither=0))
        fields = ('types', 'returning', 'events', 'events_56', 'events_305', 'max_gap')
        for label, status, expected in (
                ('pairs', 'new', (1057, 96, 100, 32, 0, 249)),
                ('pairs', 'entry', (4027, 125, 133, 67, 4, 457)),
                ('panel', 'new', (268, 31, 34, 13, 0, 173)),
                ('panel', 'entry', (1383, 42, 47, 26, 1, 320))):
            self.assertEqual(tuple(data[label][status][k] for k in fields), expected)
