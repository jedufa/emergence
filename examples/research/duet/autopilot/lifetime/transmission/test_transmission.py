import json
import unittest

from . import analysis as s, run


class Transmission(unittest.TestCase):
    def test_scoring(self):
        strand = 's'+'4333333433'  # input +1, gather +1
        self.assertEqual(len(s.signature('s', 's', 96)), 96)
        self.assertEqual(s.signature('s', 's', 96), (0,)*96)
        self.assertEqual(s.signature('s', strand, 96), (0, 0, 0, 0, 96, 0)*16)
        self.assertEqual(s.signature(strand, 's', 96), s.signature('s', strand, 96))
        with self.assertRaises(ValueError):
            s.decode('s4')

    def test_physical_copies(self):
        # Distinct physical donors of an identical empty sequence remain distinct.
        data = dict(gain=96, first_child=257, entry=[[1,'s','s'], [2,'s','s']],
                    donors=[[2, 5]], last=[257])
        origin = dict(seed=1, births=0, normal_births=1, active=2, normal_active=1)
        result, first = s.recount(data, origin, 1)
        self.assertIsNone(first)
        self.assertEqual(result[-1]['copies'], 2)
        self.assertEqual(result[-1]['entry_donors'], 2)
        self.assertEqual(result[-1]['sequences'], 1)
        for donors in ([[2, 3]], [[5, 514]], [[0, 2]]):
            with self.assertRaises(ValueError):
                s.recount(dict(data, donors=donors), origin, 1)

    def test_native_receipt_rejection(self):
        blank = 'G 0 s s 96'+' 0'*96+'\nE 1 0\nE 2 0\nB 257 1 2 0 0 2 4\nL 257 2 4\n'
        self.assertEqual(s.compress(blank.encode(), 257, 1)['donors'], [[2, 4]])
        for old, new in (('96 0', '96 1'), ('1 2 0 0', '1 2 2 0'), ('L 257 2 4', 'L 257 2 5')):
            with self.assertRaises(ValueError):
                s.compress(blank.replace(old, new).encode(), 257, 1)

    def test_public_recount(self):
        result = run.verify()
        self.assertEqual((result['worlds'], result['births']), (17, 48838))
