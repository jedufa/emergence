import unittest

from . import run


class Operation(unittest.TestCase):
    def test_equal_and_unequal_widths(self):
        strand = 's4333333433'
        x, y = (strand, 's'), ('s', strand)
        self.assertEqual(run.code((strand, strand), x, y), 31)
        self.assertEqual(run.code(('s', 's'), x, y), 0)
        self.assertEqual(run.code(x, x, y), 1)
        self.assertEqual(run.code(x, x, (strand, strand)), 21)
        # One rank allele differs, but this controller uses index ordering.
        silent = ('s4433333433', 's')
        self.assertEqual(run.code(x, x, silent), 5)

    def test_replacements_never_feed_back(self):
        event = dict(first_child=3, entry=[[1,'s','s4333333433'], [2,'s4333333433','s']],
                     donors=[[3, 4], [6, 2]])
        _, codes = run.material(event)
        self.assertEqual(list(codes), [31, 11])
        with self.assertRaises(ValueError):
            run.material(dict(event, donors=[[5, 6]]))

    def test_impossible_codes(self):
        for code in (2, 9, 17, 19, 32, 63):
            with self.assertRaises(ValueError):
                run.counts(bytes([code]))
        with self.assertRaises(ValueError):
            run.verify(record=True)

    def test_archived_births(self):
        rows = run.verify()
        self.assertEqual(len(rows), 17)
        self.assertEqual(sum(r['births'] for r in rows), 48838)
        for r in rows:
            self.assertLessEqual(r['eligible'], r['births'])
            for k in ('pair', 'response'):
                self.assertEqual(sum(r[f'{k}_{i}'] for i in range(3)), r['eligible'])
