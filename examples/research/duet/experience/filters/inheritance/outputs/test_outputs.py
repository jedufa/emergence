"""Partial score changes and interpretation of the joint endpoint."""
import unittest

from examples.research.duet.experience.filters.inheritance.outputs import verify as v


class OutputSplit(unittest.TestCase):
    def row(self,mode,counts,actual):
        r=[""]*3+list(map(str,counts))
        stats=dict.fromkeys(v.run.ref.MUTATION,0)
        stats.update(eligible_age=4,unequal_readings=3,altered=actual,decisions=5,exposure=24,
                     births=2,checked_copies=4)
        v.check_delta(r,mode,stats)
        return stats

    def test_partial_cancellation(self):
        counts=[16,4,1,1,2,2,2,1,1,2]
        self.assertEqual(self.row("named",counts,2)["cancel"],1)
        self.row("other",counts,2)
        self.row("all",counts,2)

    def test_contradictory_totals(self):
        for counts,actual in [([16,4,1,1,2,2,2,1,1,3],3),([16,4,1,1,1,2,2,1,1,2],2),
                              ([16,4,1,1,2,2,2,1,1,2],0),([16,4,1,1,2,2,2,0,0,4],4)]:
            with self.subTest(counts=counts),self.assertRaises(ValueError):
                self.row("all",counts,actual)

    def test_partial_changes_can_be_larger_than_full(self):
        counts=[16,4,1,1,2,3,2,2,2,1]
        for mode,actual in zip(v.MODES[1:],[1,3,2]):
            self.row(mode,counts,actual)

    def test_each_pattern_once(self):
        for i in range(16):
            bits=f"{i:04b}"
            runs=[dict(seed=7,field=8,subset=s,live=int(b),sha256="matched" if int(b) else "")
                  for s,b in zip(v.MODES,bits)]
            row,=v.classify(runs)
            self.assertEqual((row["strict"],row["reverse"],row["identical"]),(i==9,i==10,(i&9)==9))
