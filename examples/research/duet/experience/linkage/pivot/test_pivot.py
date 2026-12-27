"""Small handcrafted checks separate from the recorded W32 study."""
import unittest

from examples.research.duet.experience.linkage.pivot import audit, study


def endpoint(k,lives,proposals=10):
    return dict(applied=k,living=30*int(bool(lives)),proposals=proposals,
                start=57600,ticks=14400 if lives else 400,births=100,
                decisions=100000,paid=40,digest=f"{k:064x}")


class Pivot(unittest.TestCase):
    def test_nonmonotone(self):
        def simulate(k):
            return endpoint(k,k in (1,2,6,9,10))
        ends=[simulate(0),simulate(10)]
        path,where=study.narrow(ends,simulate)
        self.assertEqual([r["applied"] for r in path],[0,10,5,7,8,9])
        self.assertEqual(where,9)
        self.assertEqual(audit.bracket(ends,path),(simulate(8),simulate(9)))
        with self.assertRaises(ValueError):
            audit.bracket(ends,path[:-1])
        with self.assertRaises(ValueError):
            audit.bracket(ends,[*ends,simulate(4),*path[3:]])
        with self.assertRaises(ValueError):
            study.narrow(ends,lambda k: endpoint(k,False))
        with self.assertRaises(ValueError):
            study.narrow([simulate(0),simulate(5)],simulate)

    def test_terminal_pair(self):
        ends=[endpoint(0,True),endpoint(1,False,1)]
        path,high=study.narrow(ends,lambda k: ends[k])
        self.assertEqual(high,1)
        self.assertEqual(audit.bracket(ends,path),tuple(ends))
        bad=[dict(ends[0],proposals=0),ends[1]]
        with self.assertRaises(ValueError):
            audit.bracket(bad,bad)

    def test_coefficients(self):
        left=[0]*12
        right=[1,1,1]+[0]*6+[-1,1,1]
        partner=[2]*12
        changed=list(audit.coefficients(1,left,right,partner))
        self.assertEqual([x["locus"] for x in changed],
                         ["input_1","rank_1","motor_1_0","edge_1_0","edge_0_1","edge_1_1"])
        self.assertEqual([x["changed_expression"] for x in changed],[0,0,1,0,0,0])
        self.assertEqual(changed[2]["expression_after"],3)
        changed=list(audit.coefficients(1,left,right,None))
        self.assertEqual([x["changed_expression"] for x in changed],[1,0,1,1,0,0])
        with self.assertRaises(ValueError):
            list(audit.coefficients(1,left,right[:-1],None))

    def test_field_exclusion_and_family(self):
        live,dead=dict(living=2),dict(living=0)
        low=[live]+16*[dead]
        high=[dead]+8*[live]+8*[dead]
        test=audit.paired(low,high,6)
        self.assertEqual((test["low_alive"],test["high_alive"],test["neither"]),(0,8,8))
        self.assertEqual((test["direction"],test["adjusted"],test["passed"]),("opposite",6/128,1))
        self.assertEqual(audit.paired(low,high,7)["passed"],0)
        test=audit.paired([live]+16*[live],[dead]+16*[live],3)
        self.assertEqual((test["direction"],test["adjusted"],test["both"]),("tie",1,16))
        with self.assertRaises(ValueError):
            audit.paired(low[:-1],high,1)
        with self.assertRaises(ValueError):
            audit.paired(low,low,1)

    def test_assignments(self):
        study.assignments()
        s=study.run.ref.SEEDS
        self.assertEqual(study.keys(s[0],s[0])[0],3949000011)
        self.assertEqual(study.keys(s[-1],study.run.fields(s[-1])[-1])[-1],
                         3949000011+11*(81920-1))

    def test_replay_prefix(self):
        key=study.run.ref.SEEDS[0]
        order=[key,*study.keys(key,key)]
        ends=[endpoint(0,True),endpoint(10,False)]
        def outcomes(test):
            return [dict(test,field=f,start=57800,ticks=test["ticks"]-200,births=50,
                         decisions=test["decisions"]-80000) for f in order]
        low,high=map(outcomes,ends)
        def verify():
            audit.replays(key,key,dict(step=57800),ends,low,high)
        verify()
        low[0]["births"]-=1
        with self.assertRaises(ValueError):
            verify()
        low[0]["births"]+=1
        low[1]["field"]=key
        with self.assertRaises(ValueError):
            verify()


if __name__=="__main__":
    unittest.main()
