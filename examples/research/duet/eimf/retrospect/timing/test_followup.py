"""Prevent accidental reweighting, unsanctioned substitutions or incomplete replays."""
import shutil
import unittest
from unittest.mock import patch

from . import fresh, source, vanished


class Followup(unittest.TestCase):
    def test_paired_contrast(self):
        # A pair contributes the mean over its tapes. The two pair scores
        # are 1 and 0, even though there are six individual rows.
        rows = [[[1, 0]]*3, [[1, 1], [1, 0], [0, 1]]]
        stats = fresh._contrast(rows, 0, 1)
        self.assertEqual((stats['pairs'], stats['trials'], stats['left'], stats['right'],
                          stats['both']), (2, 6, 5, 2, 1))
        self.assertEqual(stats['mean'], 0.5)
        self.assertEqual(stats['standard_error'], 0.5)
        self.assertIsNone(fresh._contrast([], 0, 1)['mean'])
        with self.assertRaises(ValueError):
            fresh._contrast([rows[0], rows[1][:2]], 0, 1)

    def test_no_advantage_no_cherry_picking(self):
        pairs = [dict(donor=18075024+i, recipient=18074000+i, gain=None, trials=[])
                 for i in range(fresh.PAIRS)]
        self.assertEqual(fresh.summarize(pairs, False)['decision'], 'UNRESOLVED')
        with self.assertRaises(ValueError):
            fresh.summarize(pairs[:-1], False)
        with self.assertRaises(ValueError):
            fresh.summarize(pairs[::-1], False)
        # Young and mature contributions are equally weighted. A benefit
        # only at 512 ticks cannot drive the 4096-tick decision.
        for pair in pairs[:150]:
            pair.update(gain={'serial': 301}, trials=[[1]+[0]*18 for _ in range(32)])
        self.assertEqual(fresh.summarize(pairs, False)['decision'], 'BELOW_TARGET')
        for pair in pairs[:150]:
            for row in pair['trials'][:16]:
                row[3] = 1
        report = fresh.summarize(pairs, False)
        self.assertEqual(report['decision'], 'ABOVE_TARGET')
        self.assertEqual(report['follow_4096']['combined']['edited_minus_parent']['mean'], 0.5)
        self.assertEqual(report['follow_4096']['young_minus_mature_edited']['mean'], 1.0)

    def test_require_complete_sample(self):
        with self.assertRaises(ValueError):
            vanished.summarize([None]*1536, False)
        with self.assertRaises(ValueError):
            fresh.decode(b'', 0)
        with self.assertRaises(ValueError):
            fresh.build(jobs=9)
        with patch.dict(fresh.FRESH_INPUTS, {'fresh.cpp': '0'*64}):
            self.assertEqual(fresh.build()['status'], 'UNKNOWN')
        with patch.dict(vanished.LOST_INPUTS, {'vanished.cpp': '0'*64}):
            self.assertEqual(vanished.build()['status'], 'UNKNOWN')

    @unittest.skipUnless(shutil.which('c++'), 'C++17 required')
    def test_new_population(self):
        with source.compiled(fresh=True) as (binary, _):
            raw = fresh.capture(binary, 1)
        result = fresh.decode(raw, 1)
        self.assertEqual(len(result['trials']), 32)
        with self.assertRaises(ValueError):
            fresh.decode(raw.replace(b'18075025', b'18075026', 1), 1)
        with self.assertRaises(ValueError):
            fresh.decode(raw.replace(b'Y 4096 1 ', b'Y 4096 2 ', 1), 1)
        with self.assertRaises(ValueError):
            fresh.decode(b''.join(raw.splitlines(keepends=True)[:-1]), 1)

    @unittest.skipUnless(shutil.which('c++'), 'C++17 required')
    def test_first_lost_rule(self):
        with source.compiled(vanished=True) as (binary, pins):
            raw = vanished.capture(binary, 6000012)
        result = vanished.decode(raw, pins, 6000012)
        self.assertEqual(result['gain']['word'], str(vanished.WORD))
        self.assertEqual((result['gain']['serial'], result['gain']['tick']), (3352, 1349))
        self.assertEqual(len(result['trials']), 32)
        with self.assertRaises(ValueError):
            vanished.decode(raw, pins, 6000013)
        with self.assertRaises(ValueError):
            vanished.decode(raw.replace(b'V 0 0 ', b'V 0 1 ', 1), pins, 6000012)
