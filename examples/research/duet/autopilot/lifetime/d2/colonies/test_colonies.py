"""Small semantic tests plus exact reproduction of the closed-loop counts."""
from collections import Counter
import json
import unittest
from . import experiment as x, strategy, lineage

class Colonies(unittest.TestCase):
    def test_outcomes(self):
        self.assertEqual(x.summary(),json.loads((x.HERE/'discovery.json').read_text()))

    def test_confirmation(self):
        self.assertEqual(strategy.recount(),json.loads((x.HERE/'policy.json').read_text()))

    def test_offers(self):
        for name,n in zip(x.SCHEDULES,[66,84],strict=True):
            tape=list(x.offers(33,name))
            self.assertEqual(len(tape),n)
            for phase in range(3):
                offers=[(c,t) for k,_,c,t,_ in tape if k==phase and c]
                self.assertEqual(len(set(offers)),4)
                self.assertEqual(len(set(Counter(offers).values())),1)
                self.assertGreaterEqual(len(offers),16)

    def test_equivalent_policy(self):
        # The previously optimized table independently calibrates action and energy.
        g=12+(1424<<6)
        self.assertEqual(lineage.preference(g),1)
        for test in x.assess(g,43).values():
            self.assertEqual(test['full'],test['sham'])
            self.assertEqual(test['full'],test['last'])
            self.assertEqual(test['full']['deaths'],0)
            self.assertGreater(test['full']['erase_net_correct'],0)

    def test_terminal_cost(self):
        r=x.lifetime(63,'full',1,[(0,i,-1,1,False) for i in range(1,17)])
        self.assertEqual((r['deaths'],r['net'],r['ticks']),(1,-40,4))
        self.assertEqual(r['correct0'],0)

    def test_recent_override(self):
        g=12+(1424<<6)
        args=(g,'two',1,[(1,0),(0,0)],0,0,1,False,0,True)
        self.assertEqual(x.transition(*args),0)
        self.assertEqual(x.transition(g,'full',*args[2:]),1)
        self.assertEqual(x.transition(g,'clear',*args[2:]),0)

    def test_transfer(self):
        data=json.loads((x.HERE/'transfer.json').read_text())
        rows=x.records()
        ids={str(i) for (i,g,m),r in rows.items() if g==m==1 and r['live']}
        self.assertEqual(set(data['draws']),ids)
        self.assertEqual(len(data['receipt']['archives']),4)
        self.assertEqual(len(set(data['receipt']['sources'].values())),2)
        for i,r in data['draws'].items():
            g=rows[int(i),1,1]['draw']
            arms={p:{a:Counter(s) for a,s in t.items()} for p,t in r['arms'].items()}
            self.assertEqual(r['voluntary'],x.qualifies(g,arms))
        for pattern,table in data['totals'].items():
            for arm,values in table.items():
                c=Counter()
                for r in data['draws'].values():
                    c.update(r['arms'][pattern][arm])
                self.assertEqual(dict(c),values)
                self.assertEqual(c['copies'],256)
            for k,v in table['sham'].items():
                self.assertEqual(table['full'][k],v)
            self.assertEqual(table['full']['first_matched'],256)
