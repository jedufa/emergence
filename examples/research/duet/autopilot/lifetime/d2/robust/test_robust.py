"""Check the amplitude boundary, single-link edits and pulse response."""
import json
from itertools import product
import unittest

from . import impulse, probe as p, run


class Robust(unittest.TestCase):
    def test_links(self):
        old = p.ORDER.strands()[0]
        self.assertEqual(p.design('original'), p.ORDER)
        for mode, targets in [('E',[61]), ('F',[79]), ('both',[61,79])]:
            strand, right = p.design(mode).strands()
            self.assertEqual(right, ())
            self.assertEqual([i for i,(a,b) in enumerate(zip(old,strand,strict=True)) if a!=b], targets)
            for i in targets:
                self.assertEqual((old[i],strand[i]), (0,1))

    def test_formula_at_edges(self):
        for mode, (a,d), g, (s,h,q) in product(
                p.MODES, ((1,47),(47,47),(24,25),(25,45),(25,46),(24,24)), p.GAPS, p.AXES):
            net = p.design(mode)
            old = p.ZERO
            for x in p.ordered(a,d,g,s,h,q):
                old = net.step(old, x)
            self.assertEqual(old, p.final(mode,a,d,g,s,h,q))

    def test_native_framing(self):
        payload, answers = run.trial(p.design('both'), run.grid('both', 24))
        self.assertEqual(len(payload.splitlines()), 47*16)
        self.assertEqual(run.compare(b'unsampled\nanswer\n', [(2,b'answer')]), 2)
        for raw in (b'answer\n', b'unsampled\nwrong\n', b'unsampled\nanswer\nextra\n'):
            with self.assertRaises(ValueError):
                run.compare(raw, [(2,b'answer')])

    def test_controls(self):
        result = run.report()
        saved = json.loads(run.FILE.read_bytes())
        self.assertEqual(saved.pop('native')['segments'], 141952)
        self.assertEqual(saved, result)
        self.assertEqual([result['grid'][k]['passed'] for k in p.MODES], [49,49,23,83])
        self.assertEqual(result['grid']['both']['predicted'], 78)
        for row in result['controls'].values():
            self.assertEqual([row[k] for k in ('normal','sham','reset','ablated','level')], [8,8,4,4,4])

    def test_one_scalar(self):
        self.assertEqual(impulse.coef(0), (1,0,1,1,0,0))
        self.assertEqual(impulse.coef(15), (-1,1,-8,6,9,-5))
        with self.assertRaises(ValueError):
            impulse.guaranteed(24,47,1,False)
        data = impulse.check_all()
        self.assertEqual(data, json.loads((run.HERE/'impulses.json').read_bytes()))
        for key, counts in [('all',[28,10,0]), ('gap',[45,28,8,2,0])]:
            self.assertEqual([r['pass_count'] for r in data['counts'][key]], counts)
