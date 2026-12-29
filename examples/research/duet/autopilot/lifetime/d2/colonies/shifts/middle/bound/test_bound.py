"""Small executable checks. The command in README reruns both full evaluators."""
from collections import Counter
from fractions import Fraction as F
import json
import unittest

from . import audit, mechanism, run

OFFERS=run.OFFERS


def table(code):
    return tuple((int(k[0]),int(k[1:],16)) for k in code.split('-'))


class Bound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=OFFERS.read_bytes()
        cls.paths=audit.load(cls.raw)
        cls.results=json.loads((run.HERE/'results.json').read_bytes())

    def test_class(self):
        rows=audit.rows()
        self.assertEqual(Counter(k for k,_ in rows),{0:8,1:16,3:32,7:64,6:32,4:16})
        self.assertEqual(len({audit.canonical(k,1) for k in rows}),72)
        self.assertEqual(len({audit.canonical(k,2) for k in rows}),168)
        self.assertEqual(sum(not bits&8 for _,bits in rows),104)
        for k in rows:
            for meal,_,up in audit.expanded(k):
                self.assertTrue(meal or not up)

    def test_packet_identity(self):
        self.assertEqual([run.scheduled(paths) for paths in self.paths],[
            dict(extreme=4608,middle=[1672,1912,1024]),dict(extreme=6924,middle=[876,920,512])])
        for column in (4,5,6,7,8):
            row,remaining=self.raw.split(b'\n',1)
            parts=row.split()
            parts[column]=str(1-int(parts[column])).encode()
            with self.assertRaises(ValueError):
                audit.load(b' '.join(parts)+b'\n'+remaining)

    def test_payment_and_terminal_credit(self):
        # T2 can reward a different action than the scoring target.
        # Seven harmful gathers are lethal with overshoot of six.
        path=[(1,1,1,0)]*8
        play=mechanism.play(((7,0),(7,0)),[path])
        self.assertEqual((play['net'],play['survived'],play['ticks'],play['extreme']),(-70,0,7,7))
        _,score=next(audit.parallel([path],[(7,0)]))
        self.assertEqual(tuple(play.values()),score)
        for length in (63,64,88):
            path=[(2,0,0,0)]*length
            _,record=next(audit.parallel([path],[(0,0)]))
            self.assertEqual(record[1],int(length<64))
            self.assertEqual(record[-1],min(length,64))

    def test_unrounded_objective(self):
        counts=dict(extreme=10,middle=[2,3,7])
        # Ten scheduled extremes and six reached middle decisions.
        record=(-16,0,16,0,0,9,0,2,4,0,2,4)
        self.assertEqual(run.metrics(record,counts),(-16,F(4,7),True))
        self.assertFalse(run.metrics((*record[:5],8,*record[6:]),counts)[2])

    def test_tied_witnesses(self):
        for task,paths in enumerate(self.paths,start=1):
            t=self.results[f'T{task}']
            expected={}
            for name in ('best_net','best_middle','unrestricted_middle'):
                for code in t[name]['tables']:
                    score=mechanism.play(table(code),paths)
                    self.assertEqual(score['net'],t[name]['tie_energy'][code])
                    net,value,eligible=run.metrics(tuple(score.values()),t['scheduled'])
                    if name=='best_middle':
                        self.assertTrue(eligible)
                    self.assertEqual(net if name=='best_net' else value,F(t[name]['value']))
                    expected[table(code)]=tuple(score.values())
            keys=sorted({k for pair in expected for k in pair})
            parallel=dict(audit.parallel(paths,keys))
            self.assertTrue(expected.items()<=parallel.items())
        cross=self.results['transfer']
        for code in cross['tables']:
            scores=[tuple(mechanism.play(table(code),paths).values()) for paths in self.paths]
            values=[run.metrics(row,run.scheduled(paths))
                    for row,paths in zip(scores,self.paths,strict=True)]
            self.assertTrue(all(v[2] for v in values))
            self.assertEqual([v[0] for v in values],cross['tie_energy'][code])
            self.assertEqual(min(v[1] for v in values),F(cross['value']))

    def test_frontier(self):
        records={((0,i),(4,0)):(net,F(h,10),True)
                 for i,(net,h) in enumerate(((15,4),(12,5),(12,5),(9,5),(11,4),(12,3)))}
        curve=run.frontier(records,records)
        self.assertEqual([(v['middle'],v['net'],len(v['tables'])) for v in curve],
                         [(F(1,2),12,2),(F(2,5),15,1)])

    def test_packet_mechanism(self):
        saved=json.loads((run.HERE/'mechanism.json').read_bytes())
        self.assertEqual(mechanism.report(OFFERS),saved)
        self.assertEqual(saved['scores']['410-639'],self.results['T2']['best_net']['representative']['counters'])
