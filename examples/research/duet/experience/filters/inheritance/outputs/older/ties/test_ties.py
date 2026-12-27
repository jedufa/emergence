"""Checks of the gate, its probe partition and fresh-field comparisons."""
import unittest

from examples.research.duet.experience.filters.inheritance.outputs.older.ties import run, verify


def row(**edits):
    group=dict.fromkeys(run.EXTRA,0)
    group.update(tie_possible=21,non_tie_possible=10)
    group.update(edits)
    return ["0","0","0",*map(str,group.values())]


def observation(**edits):
    v=dict(eligible_age=40,exposure=160,samples=0,available=0,
           D_to_E_scores=0,D_to_E_choices=0,D_to_E_gather=0,D_to_E_rest=0)
    v.update(edits)
    return v


class TieTest(unittest.TestCase):
    def test_fields(self):
        self.assertEqual(len(set(run.FIELDS)),16)
        self.assertEqual(run.FRESH,[3770000021+8303*i for i in range(12)])
        self.assertEqual([x for g in run.groups(False) for x in g],run.FIELDS)
        self.assertEqual(run.groups(True),[[run.old.FIELD,run.FRESH[0]]])
        self.assertFalse(set(run.FRESH)&set(run.old.base.FIELDS+run.old.base.ref.SEEDS))

    def test_gate(self):
        for j,count in enumerate((0,31,21,10)):
            verify.check_gate(row(),observation(available=count),j)
            with self.assertRaises(ValueError):
                verify.check_gate(row(),observation(available=count+1),j)
        for bad in (dict(tie_possible=-1),dict(tie_possible=31),dict(non_tie_possible=20)):
            with self.assertRaises(ValueError):
                verify.check_gate(row(**bad),observation(),0)

    def test_probes(self):
        x=dict(tie_sampled=12,non_tie_sampled=3,tie_scores=6,non_tie_scores=2,
               tie_actions=3,non_tie_actions=1,tie_gather=1,tie_rest=2)
        obs=observation(samples=16,D_to_E_scores=8,D_to_E_choices=4,D_to_E_gather=1,D_to_E_rest=2)
        verify.check_gate(row(**x),obs,0)
        for change in (dict(tie_sampled=15),dict(tie_scores=5),dict(tie_actions=2),
                       dict(tie_rest=3),dict(non_tie_sampled=1)):
            with self.assertRaises(ValueError):
                verify.check_gate(row(**(x|change)),obs,0)

    def test_paired_boundaries(self):
        rows=[dict(field=f,baseline=1,different_only=1,ties_only=0,panel="earlier") for f in run.old.FIELDS]
        rows.extend(dict(field=f,baseline=i<6,different_only=i<7,ties_only=0,panel="fresh")
                    for i,f in enumerate(run.FRESH))
        a,b=verify.contrasts(rows)
        self.assertEqual((a["adjusted"],a["passed"],b["adjusted"],b["passed"]),(0.0625,0,0.03125,1))
        with self.assertRaises(ValueError):
            list(verify.contrasts(rows[:-1]))
        for row0 in rows:
            row0.update(ties_only=1,baseline=1,different_only=0)
        a,b=verify.contrasts(rows)
        self.assertEqual((a["p"],a["passed"],b["losses"],b["passed"]),(1,0,12,0))


if __name__=="__main__":
    unittest.main()
