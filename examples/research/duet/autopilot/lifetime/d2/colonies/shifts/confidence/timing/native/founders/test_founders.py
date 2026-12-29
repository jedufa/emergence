"""Small offline guards, without simulation or dispatch."""
from collections import Counter
import json
import unittest

from . import observe as o


class TestFounders(unittest.TestCase):
    def test_receipt_requires_complete_order_and_terminal_hash(self):
        req, s = o.public.load('pcpu')
        with self.assertRaisesRegex(ValueError, 'assignment'):
            o.public.verify(req, s, [])
        rows = [dict(origin=j, arm=a, digest='0'*64) for j in req['origins'] for a in req['arms']]
        with self.assertRaisesRegex(ValueError, 'terminal digest'):
            o.public.verify(req, s, rows)

    def test_event_timing_cue_and_exposure(self):
        # All rows go to state one. Outcomes on the changed action are too late.
        for history, expected, cue in (
            ([(1, 0)], 'zero_only', None),
            ([(0, 1)], 'positive_only', 'blank_only'),
            ([(1, -1)], 'negative_only', 'visible_only'),
            ([(0, 1), (-1, -1)], 'both_signs', 'both_kinds'),
        ):
            life = o.Life(101, bytes([1])*96)
            counts = Counter()
            for t, (c, f) in enumerate(history):
                life.observe((t, c, f, min(t, 1), 1, 5, 5, 8), counts)
            for tick in (len(history), len(history)+1):
                life.observe((tick, 1, -1, 1, 1, 5, 0, 8), counts)
            self.assertEqual(counts[expected], 1)
            self.assertEqual(sum(counts[k] for k in o.PRIOR), 1)
            self.assertEqual(counts['all_differences'], 2)
            self.assertEqual(counts['two_or_more'], int(len(history) == 2))
            self.assertEqual(sum(counts[k] for k in o.CUES), int(cue is not None))
            if cue:
                self.assertEqual(counts[cue], 1)

    def test_same_tick_slot_replacement(self):
        self.assertTrue(o.still([1], [1], 0, 1))
        self.assertFalse(o.still([0], [1], 0, 1))
        self.assertFalse(o.still([1], [257], 0, 1))

    def test_ledger(self):
        d = json.loads((o.HERE/'results.json').read_bytes())
        self.assertEqual(set(d['observed']), set(o.TAGS))
        self.assertEqual(d['public_source'], o.public.PUBLIC)
        for tag in o.public.FILES:
            spec, s = o.public.load(tag)
            self.assertEqual(d['ordinary'][tag]['terminal'], s['d2']['outcomes_sha256'])
            if tag == 'pcpu':
                continue
            p = d['observed'][tag]
            self.assertEqual(set(p['by_origin']), set(map(str, spec['origins'])))
            self.assertEqual(p['verified_local_endpoints'], 64)
            self.assertEqual(p['totals'], dict(zip(p['columns'], map(sum, zip(*p['by_origin'].values())))))
            votes = Counter()
            for values in p['by_origin'].values():
                row = dict(zip(p['columns'], values, strict=True))
                a, b = sum(values[:2]), sum(values[2:5])
                self.assertEqual(a+b+row['dead_no_difference']+row['alive_no_difference'], 256)
                self.assertEqual(row['dead']+row['alive'], 256)
                self.assertEqual(sum(row[k] for k in o.CUES), b)
                self.assertLessEqual(row['two_or_more'], b)
                self.assertLessEqual(b, row['ever_signed'])
                votes['before' if a > b else 'after' if b > a else 'tie' if a else 'none'] += 1
            self.assertEqual(votes, Counter(p['origin_majority']))


if __name__ == '__main__':
    unittest.main()
