import json
import unittest

from . import run


class Chains(unittest.TestCase):
    def test_synthetic_switch(self):
        _, receipt, rows = run.propagate(run.synthetic(), run.BOUNDARIES)
        records = [tuple(map(int, line.split())) for line in receipt.splitlines()]
        self.assertEqual(len(records), 8*4)
        self.assertEqual([x[0] for x in records[2::4]], [0,1,1,1,0,1,0,0])
        self.assertEqual([r['changed'] for r in rows], [0, 0, 4, 4])
        self.assertEqual([r['later_response'] for r in rows], [0, 0, 2, 2])
        for i in range(8):
            # Sham has the same intact sequence order as ordinary even
            # when its nonzero installation bit marks a rewrite.
            self.assertEqual(records[4*i][1:], records[4*i+1][1:])
        self.assertTrue(all(not r[0] and not r[1] for r in records[24:]))

    def test_malformed_pedigree(self):
        source = run.synthetic()
        with self.assertRaises(ValueError):
            run.propagate(source, run.BOUNDARIES[:-1])
        for donors in ([[2, 3]], [[5, 12]]):
            with self.assertRaises(ValueError):
                run.propagate(dict(source, donors=donors), [57601])
        with self.assertRaises(ValueError):
            run.verify(record=True)

    def test_post_hoc_boundary_trace(self):
        # The entire final sample differed on both synthetic schedules.
        # Audit the ordinary tail backwards without following alternate
        # ancestry during the active phase of the operation.
        data = json.loads(run.choices.SOURCE.read_bytes())
        n = len(data['donors'])
        start = data['first_child']
        records = run.propagate(data, [57601]*(n//2)+[64801]*(n-n//2))[1].splitlines()

        def labels(code):
            offset = 4*(code//2-start)
            self.assertGreaterEqual(offset, 0)
            return tuple(int(row.split()[2+code%2]) for row in records[offset:offset+4])

        sources = set()
        for uid in data['last']:
            for side in (0, 1):
                copy = code = 2*uid+side
                while code//2 >= start+n//2:
                    prev = data['donors'][code//2-start][code%2]
                    self.assertLess(prev//2, code//2)
                    code = prev
                sources.add(code)
                self.assertEqual(labels(code), labels(copy))
        self.assertEqual(len(sources), 15)
        for code in sources:
            ordinary, sham, a, b = labels(code)
            self.assertEqual(ordinary, sham)
            self.assertNotIn(ordinary, (a, b))

    def test_recount(self):
        rows = run.verify()
        self.assertEqual(len(rows), 68)
        self.assertEqual(sum(r['births'] for r in rows), 4*48838)
        for row in rows:
            self.assertEqual(row['active']+row['later'], row['births'])
            self.assertLessEqual(row['changed'], row['installed'])
            self.assertLessEqual(row['installed'], row['active'])
            for stage in ('later', 'final'):
                self.assertLessEqual(row[stage+'_response'], row[stage+'_pair'])
                self.assertLessEqual(row[stage+'_pair'], row[stage])
                if row['arm'] in ('sham', 'ordinary'):
                    self.assertEqual(row[stage+'_pair'], 0)
                    self.assertEqual(row['changed'], 0)
