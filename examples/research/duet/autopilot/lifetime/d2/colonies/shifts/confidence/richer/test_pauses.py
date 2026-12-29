"""Audit continuity and the single edited branch independently of lifetime totals."""
import csv
import json
import unittest
from . import hold as h, pauses as p


class DelayTest(unittest.TestCase):
    def test_return_is_not_continuity(self):
        history=['pass','pass','switch/switch','pass','pass','pass']
        self.assertEqual(p.continuous(history),2)
        row=p.describe([(1,history)])
        self.assertEqual(row['continuous'],[1,1,0,0,0,0])
        self.assertEqual(row['exact'],[1,1,0,1,1,1])

    def test_recorded_delays(self):
        with (h.HERE/'pauses.csv').open() as f:
            items=list(csv.DictReader(f))
        for name,group in [('all',items),('representatives',[x for x in items if x['representative']=='1'])]:
            result=json.loads((h.HERE/'pauses.json').read_text())[name]
            for i in range(6):
                kept=[x for x in group if all(x['gap'+str(j)]=='pass' for j in range(i+1))]
                self.assertEqual(result['continuous'][i],len(kept))
                self.assertEqual(result['any_in_pool'][i],len({x['pool'] for x in kept}))

    def test_only_one_rule_changed(self):
        for pool,code,witness in h.entries():
            _,bits,modes=h.variants(pool,code,witness)
            self.assertEqual(bits,1 if pool==12000095 else 2)
            s=witness['states'][0]
            diffs=[(z,k,m) for z in range(8) for k in range(3) for m in range(3)
                   if modes['retain'][z][k][m]!=modes['reset'][z][k][m]]
            self.assertEqual(diffs,[(s,1,1)])
            self.assertEqual(modes['retain'][s][1][:2],(0,s))
            self.assertEqual(modes['reset'][s][1][:2],(0,0))
            trial=h.trial(modes,h.a.tapes(49170512,10))
            self.assertEqual(trial['no_pause_differences'],0)

    def test_results(self):
        for rec in json.loads((h.HERE/'hold.json').read_text()).values():
            for regime in h.p.b.REGIMES:
                row=rec[regime]
                d=row['retain_minus_reset']
                self.assertEqual(d['ties']+d['wins']+d['losses'],4096)
                self.assertEqual(d['mean']*4096,d['total'])
                self.assertEqual(row['no_pause_differences'],0)
