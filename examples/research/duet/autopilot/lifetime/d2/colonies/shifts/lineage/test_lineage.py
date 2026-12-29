"""Small independent checks. Run the sibling run module for full re-execution."""
import csv
from io import StringIO
import json
from pathlib import Path
import unittest

from ..theory import exact
from .ancestry import Life,TARGET,describe_bit,difference,level,score
from .run import ledger,digest
from .traces import Event,observe
from .utility import contrast,reference,rival

HERE = Path(__file__).resolve().parent


def rows(name):
    return list(csv.DictReader(StringIO((HERE/name).read_text()),delimiter='\t'))


class Decisions(unittest.TestCase):
    def test_edit_observers(self):
        self.assertEqual(level(TARGET),2)
        self.assertEqual(difference(TARGET,TARGET^(1<<18)),'')  # gain on blank
        other = TARGET^(1<<13)
        self.assertEqual(difference(other,TARGET),'a.?-')
        self.assertEqual(describe_bit(other,TARGET),
                         dict(bit=13,state=0,cue=-1,update='no_rise',before=1,after=3))
        self.assertEqual((score(other),score(TARGET)),(4,8))

    def test_intervention(self):
        x = Life(1,TARGET,0,0,5,'X',0,1,0,level=2)
        events = [Event(1,1,0,-1,1,0,0,1,-10,3,54,0),
                  Event(1,2,0,0,1,0,3,0,-1,2,53,0),
                  Event(1,3,0,-1,1,0,2,1,-10,1,43,0),
                  Event(1,4,0,0,1,0,1,0,-1,1,42,0),
                  Event(1,5,0,-1,1,0,1,0,-1,1,41,0)]
        records,stats = observe([None,x],x,events)
        self.assertEqual([r['delta'] for r in records],[None,None,-9,None,9])
        self.assertEqual(records[2]['evidence'],'one_gap')
        self.assertEqual((stats['updates'],stats['queries'],stats['delta']),(2,2,0))
        x.end = 2
        _,short = observe([None,x],x,events[:2])
        self.assertEqual((short['pending'],short['queries']),(1,0))
        with self.assertRaises(ValueError):
            observe([None,x],x,[events[0],events[1]._replace(sign=-1)])

    def test_rivals_and_attrition(self):
        for start in range(4):
            self.assertTrue(exact.universal(rival('switch',start),start))
        self.assertEqual(difference(rival('switch',0),TARGET),'')
        for s in (0,1):
            hold = rival('hold',s)
            reverse = rival('reverse',s)
            self.assertEqual(exact.destination(hold,0,0,0),0)
            self.assertEqual(exact.destination(reverse,0,0,0),1)
            self.assertTrue(difference(hold,reverse))
            self.assertEqual(exact.rows_of(hold)[0],1 if s==0 else 4)
            self.assertEqual(exact.rows_of(reverse)[0],1 if s==0 else 4)
        tape = [(-1,-1),(0,0)]*100 + [(1,-1)]
        # A controller always resting dies after 64 ticks. It has seen
        # only 31 returns, 32 signed offers. All starts share this duration.
        self.assertEqual(reference(0,tape,0),(-256,4,62,400,64))

    def test_matching(self):
        sample = {(1,1):[(100,1,4,8,90)],(2,1):[(55,2,3,8,87)]}
        pair = [(1,1),(2,-1)]
        self.assertEqual(contrast(sample,pair,1),((45,-1,1,8),))
        sample[2,1][0] = (55,2,3,12,87)
        with self.assertRaises(ValueError):
            contrast(sample,pair,1)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE/'results.json').read_text())

    def test_target(self):
        self.assertEqual(self.data['ledger'],digest(ledger()))
        line = rows('path.tsv')
        self.assertEqual((len(line),int(line[-1]['genome'],16)),(700,TARGET))
        self.assertTrue(all(b['parent']==a['id'] for a,b in zip(line,line[1:])))
        self.assertEqual(sum(bool(x['bit']) for x in line),self.data['path']['edits'])
        ticks = [x for x in rows('ticks.tsv') if x['id']==line[-1]['id']]
        self.assertEqual([(int(t['tick']),int(t['cue']),int(t['energy'])) for t in ticks],
                         [(65535,-1,54),(65536,0,53)])

    def test_episodes(self):
        entries = rows('entries.tsv')
        for stats in self.data['classes']:
            group = [e for e in entries if int(e['threshold'])==stats['threshold']]
            self.assertEqual(len(group),stats['entries'])
            self.assertEqual(sum(int(e['branch_size']) for e in group),stats['carriers'])
            self.assertEqual(sum(int(e['final']) for e in group),stats['final'])
            self.assertEqual(sum(int(e['previous'])==0 for e in group),stats['new_on_path'])

    def test_projection(self):
        data = self.data['utility']
        for route,bits in [('first_route',[13,35]),('entry_route',[35,13])]:
            edits = data['background'][route]
            self.assertFalse(any(e['projection_witness'] for e in edits))
            self.assertEqual([e['bit'] for e in edits if e['witness']],bits)
        outcomes = rows('utility.tsv')
        self.assertEqual(len(outcomes),3*data['genomes'])
        self.assertEqual(len({r['returns'] for r in outcomes}),1)
        for q in (0,1,8):
            def value(label):
                word = data['variants'][label]
                return next(r for r in outcomes if r['genome']==word and r['rate']==str(q))
            for key in ('net','deaths','hits','signed_correct'):
                self.assertEqual(value('entry')[key],value('final')[key])
                self.assertEqual(value('final')[key],value('switch_0')[key])
                self.assertEqual(value('bit35')[key],value('revert')[key])

    def test_epistatic_reversion(self):
        line = rows('path.tsv')
        edited = [r for r in line if r['bit']=='35']
        self.assertEqual([r['born'] for r in edited],['130','23579'])
        self.assertEqual([bool(r['witness']) for r in edited],[False,True])
        self.assertEqual(edited[0]['before'],edited[1]['after'])
        self.assertEqual([r['bit'] for r in line if r['witness']][-4:],['14','57','35','13'])
        self.assertEqual(sum(r['paired']=='4' for r in line),92)

    def test_exposure_accounting(self):
        overview = self.data['exposure']['overview']
        self.assertEqual(overview['chosen'],231084)
        logs = rows('ticks.tsv')
        for case in self.data['exposure']['cases']:
            events = [r for r in logs if int(r['id'])==case['id']]
            self.assertEqual(len(events),case['ticks'])
            self.assertEqual(sum(int(r['delta'] or 0) for r in events),case['delta'])
            self.assertEqual(sum(int(r['switch']) for r in events),case['switches'])
        for span in ('life','to_birth'):
            group = [r for r in rows('exposure.tsv') if r['span']==span]
            totals = overview[span]
            self.assertEqual(len(group),overview['full_ancestors'])
            for k in ('queries','updates','delta','returns','right_returns'):
                self.assertEqual(sum(int(r[k]) for r in group),totals[k])
            self.assertEqual(totals['queries']+totals['pending'],totals['harmful'])
            by_source = totals['by_evidence']
            self.assertEqual(sum(v['right'] for v in by_source.values()),totals['right_queries'])
