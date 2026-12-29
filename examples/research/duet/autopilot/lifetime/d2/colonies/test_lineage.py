"""Cross-check pilot ancestry, policy equivalence and off-policy counterexamples."""
from collections import Counter
import json
import unittest

from . import lineage as q


class Witness(unittest.TestCase):
    def test_founders_match_standard_cpp_outputs(self):
        # C++ mt19937_64, acceptance and row order in evolve.cpp. A decimal
        # table number and one LF per cell, pool order 0..127 then 1000000..1000511.
        digest = q.sha256()
        for ids, expected in (
                (range(128),'d83c057e2d9de0197eab543fab818edafd191f2cd88bb7693bc93520076c5a4e'),
                (range(1000000,1000512),'dd0434f55bf1afe88e091bfa64f865d7ad2b83aaba292eb556222803a24bde36')):
            for i in ids:
                digest.update(''.join(f'{g}\n' for g in q.founders(i)).encode())
            self.assertEqual(digest.hexdigest(), expected)

    def test_closed_policy_dormant_bits(self):
        g = 194657
        self.assertEqual(q.preference(g), -1)
        self.assertEqual(q.preference(222732), 1)
        self.assertFalse(q.equivalent(g, 222732))
        self.assertEqual(q.preference(-1), 0)
        self.assertFalse(q.equivalent(g, g ^ (1<<14)))
        for b in (9,11,13,15):
            self.assertTrue(q.equivalent(g, g ^ (1<<b)))
        for b in (6,7,8,10,12,14,16,17):
            self.assertFalse(q.equivalent(g, g ^ (1<<b)))

    def test_unreachable_state_passes(self):
        g = 186401
        self.assertEqual(q.hits(g), 16)
        self.assertEqual(q.preference(g), 0)
        self.assertTrue(q.equivalent(g, 1))  # Gather negative forever.
        for cue, good in q.SEEN:
            self.assertEqual(q.step(g, 0, cue, good)[1], 0)

    def test_ledger(self):
        d = q.audit(q.HERE/'pools.csv')
        self.assertEqual(d, json.loads((q.HERE/'lineage.json').read_bytes()))
        self.assertEqual((d['occupied'], d['passing'], d['genotypes']), (32,28,19))
        self.assertEqual(sorted(len(g['ids']) for g in d['classes']), [1,1,1,9,16])
        zero = [r for r in d['draws'] if r['initial']==0 and r['hits']==16]
        self.assertEqual([r['id'] for r in zero], [12,33,37,42,102,111])
        self.assertTrue(all(r['edge']['bit']==14 and r['edge']['endpoint_revert']=='fail'
                            and r['preference'] for r in zero))
        self.assertEqual(Counter(r['edge']['bit'] for r in d['draws'] if 'edge' in r),
                         {14:14,8:5,12:3,10:2,13:1})
        with self.assertRaises(ValueError):
            q.crossing(dict(prior=194657, acquired=194657))

    def test_legal_space(self):
        count = passed = matches = 0
        for g in range(1<<18):
            if not q.legal(g):
                continue
            count += 1
            hits = q.hits(g)
            passed += hits == 16
            if q.preference(g):
                matches += 1
                self.assertEqual(hits,16)
        self.assertEqual((count,passed,matches), (147456,800,32))
