"""Synthetic timing and settlement records plus public aggregate checks."""
import io
import json
import unittest

from . import run as r


class Timing(unittest.TestCase):
    def test_terminal_frame(self):
        start = r.START
        c = r.native.census
        one = c.HEADER.pack(start+1, 2, 60, 1) + c.ACTOR.pack(4, 1, 1023, 0, 61, -2, 0)
        end = c.HEADER.pack(start+2, 2, 60, 0)
        def frames(raw):
            return list(r.native.frames(io.BytesIO(raw), start+2))
        self.assertEqual(frames(one+end), [(start+1, 2, ((4, 1, 1023, 0, 61, -2, 0),)),
                                           (start+2, 2, ())])
        for bad in (one+one, one+end[:-1], one[:-1], one+end+b'!', end):
            with self.assertRaises(ValueError):
                frames(bad)

    def test_phase_partition(self):
        windows = [(r.START+i, []) for i in (1, 2, 120, 121)]
        self.assertEqual(r.select(windows, 'original'), windows[::3])
        self.assertEqual(r.select(windows, 'shifted'), windows[1:3])
        self.assertEqual(r.select(windows, 'all'), windows)

    def test_eligibility_and_both_endpoints(self):
        s = r.START
        pair = ('a', 'b')
        # Two distinct components persist, their combination lives on two boundaries.
        types = {1: ('a', 'a'), 2: ('b', 'b'), 3: pair, 4: pair}
        lives = {1: (s, s+243), 2: (s, s+243), 3: (s+1, s+2), 4: (s+123, s+124)}
        changes = [([1, 2], [], 2)] + [([], [], 2)]*242 + [([], [1, 2], 0)]
        for i, uid in ((1, 3), (123, 4)):
            changes[i:i+2] = [([uid], [], 3), ([], [uid], 2)]
        record = r.f.h.Record({}, types, lives, changes, types, {})
        spans, _ = r.f.h.verify(record, types)
        table = {pair: (1, 1, 1, -1, s+1)}
        starts = [(s+i, table if i > 2 else {}, {'a', 'b'}) for i in (1, 2, 3, 4, 123)]
        output = [rows for _, rows in r.outcomes(8, record, starts, spans)]
        self.assertEqual(output[:2], [[], []])
        self.assertEqual([rows[0][1] for rows in output[2:]],
                         [None, (8, pair, s+123), (8, pair, s+123)])
        with self.assertRaisesRegex(ValueError, 'risk set'):
            list(r.outcomes(8, record, [(s+2, table, {'a', 'b'})], spans))

    def test_return_accounting(self):
        s = r.START
        spans = {('a', 'a'): [(s+1, s+2), (s+3, s+5)],
                 ('a', 'b'): [(s+1, s+2), (s+4, s+5), (s+6, s+8)],
                 ('a', 'c'): [(s, s+2), (s+3, s+4)]}
        self.assertEqual(r.returns(1, s+122, spans), ({(1, ('a', 'b'), s+4)}, 1, 1))

    def test_repeated_hits_and_half_credit(self):
        event = (1, ('a', 'b'), 18)
        far = ((1, 0, 0, -5, 1), event)
        near = ((1, 1, 1, -1, 1), event)
        miss = ((1, 0, 0, -6, 1), None)
        result = r.summarize([(4, [far]), (5, [far, miss]), (6, [near, miss])])
        self.assertEqual((result['returns_hit'], result['distant_returns_hit']), (1, 1))
        self.assertEqual(result['farther'], dict(cases=4, hits=2))
        self.assertEqual((result['max_hit_distance'], result['comparisons']), (5, 2))
        self.assertEqual((result['gain_twice'], result['near_gain']), (1, .25))
        self.assertIsNone(r.summarize([(4, [far]), (4, [miss])])['near_gain'])


class Totals(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((r.native.HERE/'results.json').read_bytes())

    def test_exposure(self):
        rows = self.data['support']
        self.assertEqual(len(rows), 15)
        self.assertEqual(r.native.digest(r.native.PLAN.read_bytes()), self.data['plan_sha256'])
        self.assertEqual((self.data['frames'], self.data['actors']), (13344, 1636051))
        for key, field in (('ticks', 'frames'), ('actors', 'actors')):
            self.assertEqual(sum(row[key] for row in rows), self.data[field])
        for row in rows:
            self.assertEqual(row['all']['windows'], row['ticks']-119)
            self.assertEqual(row['original']['windows'], row['ticks']//120)
        for group in ('original', 'shifted', 'all'):
            phase = self.data['phases'][group]
            for key in ('windows', 'informative', 'comparisons', 'gain_twice',
                        'returns_hit', 'distant_returns_hit'):
                self.assertEqual(sum(row[group][key] for row in rows), phase[key])
            for name in ('nearby', 'farther'):
                for key in ('hits', 'cases'):
                    self.assertEqual(sum(row[group][name][key] for row in rows), phase[name][key])

    def test_pooled_gain(self):
        phases = self.data['phases']
        for key in ('windows', 'informative', 'comparisons', 'gain_twice'):
            self.assertEqual(phases['original'][key]+phases['shifted'][key], phases['all'][key])
        for phase in phases.values():
            total = phase['comparisons']
            numerators = {}
            for name, row in phase['scores'].items():
                self.assertEqual(row['wins']+row['ties']+row['losses'], total)
                numerators[name] = 2*row['wins']+row['ties']
                self.assertEqual(row['pooled'], round(numerators[name]/(2*total), 6) if total else None)
            diff = numerators['near'] - numerators['abundance']
            self.assertEqual(diff, phase['gain_twice'])
            self.assertEqual(phase['near_gain'], round(diff/(2*total), 6) if total else None)
        full = phases['all']
        result = full['gain_twice'] > 0 if full['comparisons'] else None
        self.assertIs(self.data['prediction'], result)

    def test_phase_support(self):
        self.assertEqual(self.data['coverage'], dict(identical=12, distinct_too_late=0, distinct_hit=88))
        prior = json.loads((r.losses.HERE/'results.json').read_bytes())
        self.assertEqual(sum(self.data['coverage'].values()), prior['pairs']['new']['events'])
        for name, expected in (('original', (102, 20, 513, 534, 30, 224, 30, 135)),
                               ('shifted', (11457, 2447, 59294, 65516, 3453, 25135, 88, 18305)),
                               ('all', (11559, 2467, 59807, 66050, 3483, 25359, 88, 18440))):
            phase = self.data['phases'][name]
            self.assertEqual((phase['windows'], phase['informative'], phase['comparisons'],
                              phase['nearby']['cases'], phase['nearby']['hits'],
                              phase['farther']['cases'], phase['returns_hit'], phase['gain_twice']),
                             expected)
            self.assertEqual((phase['farther']['hits'], phase['distant_returns_hit'],
                              phase['max_hit_distance']), (0, 0, 2))
        gain = self.data['phases']['all']['gain_twice']
        rows = [row['all'] for row in self.data['support']]
        self.assertEqual(sum(r['gain_twice'] > 0 for r in rows), 11)
        self.assertTrue(all(gain > r['gain_twice'] for r in rows))
