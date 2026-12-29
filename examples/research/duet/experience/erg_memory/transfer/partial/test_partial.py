"""Independent checks for the fixed four-panel interim analysis."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import unittest
from unittest.mock import patch

from . import __main__ as app
from . import certificates as c
from . import model as m


class Interim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Even if the remaining jobs are later recovered, leave them unread.
        read = m.e.v.read
        def restricted(path):
            if path.parent.parent == m.h.HERE and path.stem not in m.ORDER:
                raise AssertionError('outside the four-panel window')
            return read(path)
        with patch.object(m.e.v, 'read', restricted):
            cls.inputs, _, cls.new, cls.cuts = m.observed()
        cls.doc = read(c.FILE)
        cls.results = c.verify(cls.doc, cls.inputs, cls.new)

    def test_partition(self):
        self.assertEqual(len(m.ROWS), 97)
        self.assertEqual(len(m.MEASURED), 41)
        missing = {m.b.PAIRS[i-11] for i in m.SHARED}
        self.assertEqual(missing, set(combinations(('F', 'XF', 'WC', 'RC', 'WF', 'RF'), 2)))
        self.assertEqual(sum(r['rows']['committed_rows'] for _, r in self.new.values()), 174080)
        start, _, stop = self.cuts
        old = m.b.observed(stop[0].net(start[0]))
        for table in self.doc['tables']:
            pooled = tuple(sum(row[j % m.N]*n for j, n in table) for row in m.b.ROWS)
            self.assertEqual(pooled, old)

    def test_matching_local_counts_is_insufficient(self):
        # Within one block and one fixed anchor pattern, swap one outcome
        # between two patterns. Every observed block total stays unchanged.
        table = self.doc['tables'][0]
        anchor_bits = sum(1 << m.b.CODES.index(k) for k in m.ANCHORS)
        for (u, _), (v, _) in combinations(table, 2):
            diff = u ^ v
            if diff & (m.N | anchor_bits) or diff.bit_count() < 2:
                continue
            swap = diff & -diff
            new = Counter(dict(table))
            new.subtract([u, v])
            new.update([u ^ swap, v ^ swap])
            updated = [[i, n] for i, n in sorted(new.items()) if n]
            totals = tuple(sum(row[i]*n for i, n in updated) for row in m.ROWS)
            self.assertEqual(totals[:82], self.inputs[:82])
            self.assertNotEqual(totals[82:], self.inputs[82:])
            with self.assertRaisesRegex(ValueError, 'incompatible witness'):
                c.validate_witness(updated, self.inputs)
            return
        self.fail('no swap found')

    def test_direction(self):
        for side, expected in [('left', ([0, 9], [0, 12], [0, 9], [-6, 29])),
                               ('right', ([1, 7], [2, 7], [0, 7], [-4, 38])),
                               ('combined', ([1, 15], [2, 18], [0, 15], [1, 54]))]:
            keys = ('exchange_only', 'ordinary_only', 'exchange_single', 'robust_gap')
            self.assertEqual(tuple(self.results[side][k] for k in keys), expected)
        self.assertEqual(app.minimum_sum(self.inputs, self.results), 8)
        # Each block separately can even lose both rate comparisons at once.
        objectives = m.objectives(self.inputs)
        for side in ('left', 'right'):
            rows = [objectives[side+'.rate_'+k] for k in ('both', 'all')]
            self.assertTrue(any(max(sum(row[j]*n for j, n in tab) for row in rows) < 0
                                for tab in self.doc['tables']))

    def test_synthesis(self):
        result = app.report()
        groups = {r['name']: r['intervals'] for r in result['groups']}
        self.assertEqual(groups['without_pilot']['robust_gap'], [3, 69])
        self.assertEqual(groups['all']['robust_gap'], [5, 71])
        self.assertEqual(len(result['previous_enclosures_tightened']), 14)
        time = result['blank_duration']
        self.assertEqual([time[k]['ticks'] for k in ('left', 'right')], [55190, -20883])
        self.assertEqual(time['left']['common_failures'], [-60002, 98387])
        self.assertEqual(time['right']['common_failures'], [-20883, 7915])

    def test_reject_corruption(self):
        for field in ('scale', 'dual', 'table', 'inputs', 'exports'):
            damaged = deepcopy(self.doc)
            cert = damaged['proofs']['combined.robust_gap'][0]
            if field == 'dual':
                cert[field][0][1] += 100
            elif field in ('scale', 'table'):
                cert[field] = True
            else:
                damaged[field].reverse()
            with self.assertRaises(ValueError):
                c.verify(damaged, self.inputs, self.new)


if __name__ == '__main__':
    unittest.main()
