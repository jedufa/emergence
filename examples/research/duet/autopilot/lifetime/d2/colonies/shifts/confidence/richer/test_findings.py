"""Small, offline checks of the causal claims and deposited evidence."""
import csv
import json
from pathlib import Path
import unittest
from . import equivalent as eq, order, stability as st, benefit as b, balance, ancestry
from . import prices, transfer
from .window import competition, model as m, establish as d
from .. import assay as a, controls
from ..native import report as native

ROOT=Path(__file__).resolve().parent


class Findings(unittest.TestCase):
    def test_native(self):
        ref=json.loads((native.HERE/'results.json').read_text())
        self.assertEqual(json.loads(json.dumps(native.report())),ref)
        changed=json.loads((native.HERE/'data/at512.json').read_text())
        changed['summary']['contrasts'][0]['positive_pairs']+=1
        with self.assertRaises(ValueError):
            native.receipt('at512',changed)

    def test_same_prices(self):
        for name,t in controls.alternatives():
            w,l=prices.gross(t,1/32,1/8)
            self.assertAlmostEqual(m.stationary(t,1/32,1/8),10*w-9*l-1.6,places=9)
        self.assertEqual(json.loads((ROOT/'prices.json').read_text()),prices.prices())

    def test_witness(self):
        data=json.loads((ROOT/'ancestry-12000095.json').read_text())
        code=st.tables()['actual']
        self.assertEqual(len(eq.canonical(code,0)),4)
        match=order.search(code)
        self.assertEqual(match,data['controlled'])
        self.assertIsNone(order.search(code,max_ticks=8))
        self.assertEqual(match['strong'].count('G'),match['weak'].count('G'))
        self.assertEqual(match['energy'],86)
        self.assertGreater(match['p_strong']['loss'],.53)
        self.assertLess(match['p_weak']['loss'],.47)
        self.assertEqual(match['states'],[2,4])
        self.assertEqual(ancestry.background(data['ancestry']['versions'],-1),data['background'])

    def test_real_opportunities(self):
        events=[]
        for piece in (ROOT,ROOT/'repeat'):
            with (piece/'signed.csv').open() as f:
                events.extend({k:int(v) for k,v in row.items()} for row in csv.DictReader(f))
        self.assertEqual(len(events),811)
        self.assertEqual(balance.summarize(events),json.loads((ROOT/'balance.json').read_text()))
        self.assertEqual(sum(row['net']-row['alternative'] for row in events),1072)

    def test_silence(self):
        tables=st.tables()
        self.assertNotEqual(tables['cycle'],tables['reverted'])
        self.assertEqual(eq.canonical(tables['cycle'],0),eq.canonical(tables['reverted'],0))
        self.assertNotEqual(eq.canonical(tables['actual'],0),eq.canonical(tables['cycle'],0))
        weaker,sites=b.weaken(tables['actual'])
        self.assertEqual(sites,[20])
        self.assertEqual(a.gradient(a.archive.machine(weaker,True),0),0)

    def test_reversal_denominators(self):
        lives=tuple(transfer.schedules('twice',8))
        for life in lives:
            self.assertEqual(sum(k!=1 for k,*_ in life),192)
            for test in (1,2):
                self.assertEqual(sum(x[-1]==test for x in life),12)
        t=a.archive.machine(st.tables()['actual'],True)
        actual=transfer.assess(t,lives)
        self.assertEqual(actual,transfer.assess(t,lives,'sham'))
        self.assertEqual(actual['net'],a.play(t,[[(k,pay) for k,pay,*_ in life] for life in lives],9)[0])

    def test_balanced_and_rare(self):
        for key in ('retake','rare'):
            raw=''.join(p.read_text() for p in sorted(m.HERE.glob(key+'*.txt')))
            result=json.loads((m.HERE/(key+'.json')).read_text())
            self.assertEqual(d.analyze(raw,key=='rare'),result)
        point=json.loads((m.HERE/'result.json').read_text())
        terminal=(m.HERE/'terminal.csv').read_text()
        self.assertEqual(competition.analyze(terminal,point),
                         json.loads((m.HERE/'competition.json').read_text()))
