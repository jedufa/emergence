"""Small independent checks on first-choice intervention and ancestry accounting."""
import unittest

from examples.research.duet.experience.linkage.pivot.dissect import analyze as decision
from examples.research.duet.experience.linkage.pivot.ancestry import analyze as ancestry, record
from examples.research.duet.experience.origin_link import trace


class Decisions(unittest.TestCase):
    def test_complementary(self):
        names=["sensor","motor","edge"]
        d=decision.effects([0,0,0,5,0,0,0,5],names)
        self.assertEqual((d["to_high"],d["to_low"]),(2,1))
        self.assertEqual((d["alone_to_high"],d["alone_to_low"]),("","sensor motor"))
        self.assertEqual((d["required_at_high"],d["required_at_low"]),("sensor motor",""))

    def test_incomplete_revert(self):
        d=decision.effects([0,4,0,5],["a","b"])
        self.assertEqual(d["other"],1)
        self.assertEqual(d["alone_to_low"],"a")
        self.assertEqual(d["required_at_high"],"a b")
        with self.assertRaises(ValueError):
            decision.effects([0,1,1,0],["a","b"])

    def test_signed_observation(self):
        old=[0]*22
        edited=old.copy()
        edited[10]=1
        edited[17]=1
        terms=dict(step=64,uid=100,age=3,slot=1,gain=96,balances=[3,9,10],
                   native=[0,-20,-70,-80,-100,-96,-120],actions="0000",
                   low_action=0,high_action=5,low=dict(strands=[old,[]],hidden=[0,0]),
                   high=dict(strands=[edited,[]],hidden=[0,3]))
        event=dict(child=100,step=60,row=1,side=0,packet_before=old[10:],
                   packet_after=edited[10:],partner=None)
        with self.assertRaises(ValueError):  # gather tied, lower index wins
            decision.observe(event,terms)
        terms["native"][5]=-95
        terms["actions"]="0005"
        self.assertEqual(decision.observe(event,terms)["to_high"],2)
        terms["actions"]="0055"
        with self.assertRaises(ValueError):
            decision.observe(event,terms)
        terms["actions"]="0005"
        terms["age"]=2
        with self.assertRaises(ValueError):
            decision.observe(event,terms)


class Inheritance(unittest.TestCase):
    def test_key_and_mutation(self):
        for tick in (0,1,10,57600,61001):
            self.assertEqual(trace.key(tick),record.draw_key(trace.SEED,tick+1))
        for n in range(7):
            names=trace.layout(n)
            bases=[(i%7)-3 for i in range(len(names))]
            strand=trace.Material(n,dict(zip(names,bases)),{k:(1,0) for k,v in zip(names,bases) if v})
            for i in range(64):
                changed,_=trace.update(strand,i,300+i,i%2)
                width,new=ancestry.mutation(n,bases,trace.key(i),300+i,i%2)
                self.assertEqual((width,new),(changed.n,[changed.values[k] for k in trace.layout(width)]))

    def test_retention(self):
        e,s=ancestry.retained({},{},[],[0,1],(1,2,3))
        e,s=ancestry.retained(e,s,[0,1],[0,2],(2,3,4))
        self.assertEqual(e[1],(2,3,4))
        self.assertEqual(s[1],(1,2,3))
        self.assertEqual(e[0],(1,2,3))
        e,s=ancestry.retained(e,s,[0,2],[],(3,4,5))
        self.assertFalse(e or s)
        e,s=ancestry.retained(e,s,[],[0,2],(4,5,6))
        self.assertEqual(s[1],(4,5,6))

    def test_cutoff_swap(self):
        row=[400,59000,310,311,42,3,3,5,6,1]
        for uid in range(400,500):
            row[0]=uid
            r=record.transmission(7,3,100,row)
            if r["proposal"]:
                break
        self.assertGreater(r["proposal"],42)
        baseline=record.transmission(7,3,r["proposal"]-1,row)
        self.assertNotEqual(baseline["donor"],r["donor"])
        self.assertEqual(baseline["ordinary_width"],r["ordinary_width"])
        self.assertNotEqual(baseline["selected_width"],r["selected_width"])
        row[7]=3
        self.assertEqual(record.transmission(7,3,100,row)["proposal"],0)


if __name__=="__main__":
    unittest.main()
