"""Small regressions and complete timing recount without launching a population."""
import json
import unittest

from . import decisions as d, report, run
from .cohort import HERE, b, r


class Decisions(unittest.TestCase):
    def test_strict_only(self):
        rows = [(0,[],(1,0,0,0,0,0,0))]*5
        def case(rest):
            base = (rest,-5,-5,-5,-5,50,-5)
            state = (0,0,0,0,1)
            scores,winner,_ = r.score(rows,state,base)
            return d.removal(rows,d.Step(winner,0,state,base,tuple(scores)))
        self.assertEqual(case(40),(96,(0,5,86,10),(0,5,86,10)))
        self.assertEqual(case(-46),(96,None,None))
        self.assertEqual(case(50),(96,None,None))
        self.assertEqual(d.fifth(rows[:4],(1,1,1,1)),(0,)*7)

    def test_exchange_checks_both_sides(self):
        a,b = (5,0,0,0,0,9,0),(10,0,0,0,0,4,0)
        self.assertFalse(d.exchange(a,b,5))
        self.assertFalse(d.exchange(a,b,6))
        self.assertTrue(d.exchange(a,b,7))

    def test_focal_from_previous_archive(self):
        pair,trace = next((p,t) for i,p,t in r.histories() if i==b.UID)
        rows,states,actual = r.path(pair,trace)
        steps = [d.Step(act,e,states[j],tuple(base),tuple(actual[j][0]))
                 for j,(act,e,base) in enumerate(trace)]
        self.assertEqual(d.original(pair,steps[:86]),('short',None))
        label,hit = d.original(pair,steps[:87])
        self.assertEqual(label,'hit')
        self.assertEqual((hit['gap'],hit['before'],hit['after'],hit['transfer']),(83,5,0,1))
        self.assertEqual((hit['margin'],hit['altered_margin']),(140,52))
        self.assertIsNone(d.removal(rows,steps[86])[1])


class Timing(unittest.TestCase):
    def test_clocks(self):
        # The last two births fall on one tick on opposite sides of the cutoff.
        person = dict(uid=10,birth=100,choices=20,cutoff_tick=112,
                      births='15@106 1034@112 1035@112',children=3,children_1024=2)
        self.assertEqual(report.clock(person,True),(12,[6,12]))
        self.assertEqual(report.clock(person,False),(20,[6,12,12]))
        for event,letter in [(4,'before'),(6,'on'),(7,'after'),(13,'parents_without')]:
            counts = report.timing([person],{10:[event]},True)
            self.assertEqual(counts[letter],1)
        repeated = report.timing([person],{10:[12,12]},False)
        self.assertEqual((repeated['events'],repeated['distinct_choices'],
                          repeated['events_at_birth'],repeated['children_on']),(2,1,1,2))

    def test_primary_tables(self):
        run.compare(run.recount())
        data = json.loads((HERE/'summary.json').read_bytes())
        self.assertEqual(data['decisions'],47425)
        self.assertEqual(data['groups']['carriers']['people'],108)
        self.assertEqual(data['groups']['nonfocal']['gap83']['people'],6)
        self.assertEqual(data['groups']['nonfocal']['gap6']['longest'],214)
