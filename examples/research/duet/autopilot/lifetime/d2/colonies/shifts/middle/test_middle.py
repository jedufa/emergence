"""Check actual scores, private observations and the effect of shifting a boundary."""
import json
from pathlib import Path
import tempfile
import unittest
from . import measure as m
from .jitter import study as j


class MiddleTest(unittest.TestCase):
    def test_inputs(self):
        panels=m.panels()
        self.assertEqual(m.denominators(panels[1]),dict(first=1672,second=1912,third=1024,edges=4608))
        self.assertEqual(len(panels[2]),128)
        with tempfile.TemporaryDirectory() as work:
            copy=Path(work)/'altered.txt'
            copy.write_text(m.OFFERS.read_text().replace('1 0 0 0 ','1 0 0 1 ',1))
            with self.assertRaises(ValueError):
                m.panels(copy)

    def test_counters(self):
        self.assertTrue(j.matches(j.EXAMPLE,3))
        self.assertFalse(j.matches(j.EXAMPLE,1))
        self.assertFalse(j.matches(j.EXAMPLE^2,3))
        data=j.panels(j.HERE/'offers.txt')
        known=json.loads((j.HERE/'results.json').read_text())
        for name,panel in data.items():
            value=m.scalar(j.EXAMPLE,3,0,panel)
            self.assertEqual(value,known['tests'][name]['counter'])
            self.assertEqual(value['survived'],128)
            self.assertEqual(value['edges'],4400)
        hits=[known['tests'][k]['counter'] for k in j.TASKS]
        self.assertEqual(hits[0],hits[1])
        self.assertEqual(hits[0]['net']-hits[2]['net'],1024)
        self.assertEqual(hits[0]['second']+hits[0]['third'],hits[2]['second']+hits[2]['third'])

    def test_decoy_and_erasure(self):
        source=m.panels()
        values,_=m.evaluate({(v,1) for v in m.FIXED}|{(j.EXAMPLE,3)},source)
        for t in (1,2):
            for v in m.FIXED:
                self.assertEqual(len({tuple(s.items()) for s in values[v,1,t]}),1)
            for mode in (1,2):
                result=values[j.EXAMPLE,3,t][mode]
                n=m.denominators(source[t])
                self.assertTrue(all(result[k]*2<=n[k] for k in m.KEYS[:3]))
        self.assertEqual(values[j.EXAMPLE,3,1][0]['net'],17856)
