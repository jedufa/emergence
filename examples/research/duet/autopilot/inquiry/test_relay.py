"""Cross-check every binary factorial background against independent selection."""
import unittest
from itertools import product
from . import relay, policy
from .diagnose import CUBE
from why_check import relays as reference


def family(event=None,second=False):
    first = dict(uid=4,first_mating=event,offspring_count=int(bool(event)))
    other = dict(uid=5,first_mating=None,offspring_count=0)
    return dict(a=other,b=first) if second else dict(a=first,b=other)


class Relay(unittest.TestCase):
    def test_planner_matches_independent_derivation(self):
        for bits in product([0,5],repeat=8):
            f={k:family() for k in CUBE.values()}
            f['reserve']=family(dict(tick=40,mate=23,child=64))
            f['pay_a']=family(dict(tick=21,mate=11,child=51),True)
            f['refund']=family(dict(tick=46,mate=15,child=85))
            records={k:dict(family=v,target=dict(tick=20)) for k,v in f.items()}
            e=dict(zip(CUBE.values(),bits))
            q=relay.schedule(e,records)
            self.assertEqual(q,reference.plan(e,f,20))
            self.assertEqual(list(relay.operations(q)),list(reference.requests(q)))
            for value in (0,10):
                ext={**e,**{op:value for op in relay.operations(q)}}
                self.assertEqual(relay.repetition(q,ext,policy.CORE),reference.extension(q,ext,policy.CORE))

    def test_mating_priority_and_placebo(self):
        a=dict(parent='a',base='reserve',tick=91,control=90,mate=7,child=42)
        p=dict(sensors=[dict(parent='b',paid='sham',free='refund_b')],matings=[a])
        e=dict(sham=4,refund_b=0,sham_sense_b=8,refund_b_sense_b=5,
               reserve=0,reserve_bar_a_at_91=5,reserve_bar_a_at_90=0)
        self.assertEqual(relay.repetition(p,e,policy.CORE),['reserve_bar_a_at_91'])
        e['reserve_bar_a_at_90']=8
        self.assertEqual(relay.repetition(p,e,policy.CORE),['refund_b','refund_b_sense_b'])
        self.assertEqual(relay.repetition(p,e,(*policy.CORE,'refund_b')),['refund_b_sense_b'])
        e['refund_b_sense_b']=0
        self.assertEqual(relay.repetition(p,e,policy.CORE),[])

    def test_already_observed_mating_does_not_trigger(self):
        m=dict(tick=18,mate=405,child=597)
        records={k:dict(family=family(m),target={'tick':12}) for k in CUBE.values()}
        e=dict.fromkeys(CUBE.values(),43)
        e['reserve']=0
        self.assertFalse(relay.schedule(e,records)['matings'])

    def test_ceiling_includes_all_nested_comparisons(self):
        self.assertEqual(policy.PER_ORIGIN,265)
