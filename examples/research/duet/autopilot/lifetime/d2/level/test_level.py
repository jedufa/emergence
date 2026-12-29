"""Mechanism and transfer checks independent of rerunning the candidate search."""
import json
import unittest

from . import run as l


class Repeated(unittest.TestCase):
    def test_strands(self):
        left,right = l.NET.strands()
        self.assertEqual((len(left),right,sum(map(abs,left))), (90,(),48))
        self.assertEqual(max(map(abs,left)), 3)
        self.assertEqual([left[i*(i+9)+9+2*i] for i in range(6)], [1,0,1,-1,-1,0])
        self.assertEqual(left[5*14+9+2*4], 0)  # E cannot feed F.

    def test_sign_thresholds(self):
        for g in (6,7):
            for first,low,key in l.r.task.QUESTIONS:
                prefix,cue = l.r.question('level',g,first,low,key)
                state = l.ZERO
                for reading in prefix:
                    state = l.NET.step(state,reading)
                x = cue[0]
                actual = l.NET.step(l.NET.step(state,x),x)
                self.assertEqual(actual, l.query(state,x))
                d,e,f = actual[3:]
                if first == low:
                    self.assertTrue(d < 0 and e < 0)
                    self.assertEqual(f < 0, x == 24)
                elif g == 6:
                    self.assertEqual(d, 24-x)
                    self.assertTrue(e < 0 and f < 0)
                else:
                    self.assertLess(d, 0)
                    self.assertEqual((e,f), (2*x-72,3*x-72))

    def test_single_swap(self):
        result = l.report()
        self.assertEqual(result, json.loads((l.HERE/'results.json').read_bytes()))
        self.assertEqual([e['d9'] for e in result['pre_query']], [135,264,264,120])
        for gap in result['gaps'].values():
            votes = gap['votes']
            self.assertEqual(votes['none'],votes['E'])
            self.assertEqual(votes['D'],votes['full'])
            self.assertEqual(l.r.hits(votes['D']),0)
            self.assertTrue(all(x*y<0 for x,y in zip(votes['D'],votes['none'],strict=True)))
            self.assertEqual([gap[k] for k in ('reset','diagonal_off','ordered')],[4,4,4])
        other = result['transfer']
        self.assertEqual([i for i,n in enumerate(other['gaps_0_to_40']) if n==8],[6,7])
        self.assertTrue(all(n < 8 for row in other['amplitudes'].values() for n in row))
