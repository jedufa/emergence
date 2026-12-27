"""Small negative checks for age exposure, matched decisions and the entry history."""
from copy import deepcopy
import unittest

from examples.research.duet.experience.filters.inheritance.outputs.older import run, verify


def audit_row(**changes):
    values=dict.fromkeys(run.EXTRA,0)
    values.update(changes)
    return ["0","0","0",*(str(values[k]) for k in run.EXTRA)]


def observation(**changes):
    v=dict.fromkeys(verify.STATS,0)
    v.update(start=72000,ticks=19,decisions=200,active=20,eligible_age=100,exposure=600)
    v.update(changes)
    return v


class OlderTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(run.FIELDS)),4)
        self.assertEqual([x for g in run.groups(False) for x in g],run.FIELDS)
        self.assertEqual(run.groups(True),[[run.FIELD]])
        self.assertFalse(set(run.FIELDS[1:])&set(run.base.FIELDS+run.base.ref.SEEDS))
        self.assertEqual(len(run.HEADER),len(set(run.HEADER)))

    def test_eligibility(self):
        raw=audit_row(available=100,different_age=50,older_scores=50)
        verify.check_exposure(1,raw,observation())
        with self.assertRaises(ValueError):
            verify.check_exposure(1,raw,observation(exposure=599))
        for changes in (dict(available=101),dict(available=1,different_age=2),
                        dict(available=1,different_age=1,older_scores=2),dict(samples=1)):
            with self.assertRaises(ValueError):
                verify.check_exposure(2,audit_row(**changes),observation())

    def test_probes(self):
        example=dict(samples=15,F_to_E_scores=11,F_to_E_choices=10,F_to_E_gather=8,F_to_E_rest=2)
        verify.check_exposure(0,audit_row(**example),observation())
        for edit in (dict(samples=201),dict(samples=0),dict(F_to_E_scores=9),
                     dict(F_to_E_rest=3),dict(available=1),dict(F_to_E_gather=-1)):
            with self.assertRaises(ValueError):
                verify.check_exposure(0,audit_row(**(example|edit)),observation())

    def test_history_drift(self):
        expected,_=verify.reference()
        rows=[[r[0],"-1",r[2],*["0"]*len(run.EXTRA),*r[3:]] for r in expected]
        verify.validate_entry(rows,expected)
        for key in ("field","older_scores","variant","births","active","delta_named"):
            wrong=deepcopy(rows)
            wrong[-1][run.HEADER.index(key)]="42"
            with self.assertRaises(ValueError):
                verify.validate_entry(wrong,expected)

    def test_exposure_precedes_divergence(self):
        rows=[observation() for _ in range(4)]
        other=deepcopy(rows)
        other[2]["active"]=4
        other[3]["older_scores"]=50
        with self.assertRaises(ValueError):
            verify.aggregate(run.FIELD,1,other,rows)
        other[1]["older_scores"]=1
        self.assertEqual(verify.aggregate(run.FIELD,1,other,rows)["first_difference"],3)


if __name__=="__main__":
    unittest.main()
