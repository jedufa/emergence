"""Aborts on selection, exposure or paired accounting changes."""
import json
import unittest
from . import report as r, play as p, capture as c


class ForkTests(unittest.TestCase):
    def test_paired_results(self):
        rows=r.saved(c.HERE/'counts.csv')
        target=json.loads((c.HERE/'results.json').read_text())
        self.assertEqual(r.result(rows,target['anchors_sha256'],target['replay_sha256']),target)
        self.assertEqual({row['pool'] for row in rows if row['arm']==1},
                         {rec['id'] for rec in c.a.saved() if rec['acquired']})
        with self.assertRaises(ValueError):
            r.result(rows[:-1],'','')
        rows[1]['old_right']+=1
        with self.assertRaises(ValueError):
            r.result(rows,'','')

    def test_input_conditions(self):
        setup=c.setup()
        self.assertIn('if(start<0 && o.acquired)',setup)
        self.assertIn('x.rec.labels[first]^2',setup)
        body=p.source()
        self.assertIn('pop[focal].state=start;',body)
        self.assertNotIn('pop[focal].g=',body)
        self.assertNotIn('pop[focal].sign=',body)

    def test_missing_and_repeated_tapes(self):
        line=b'1 1 0 1 '+b'0 '*20+b'\n'
        for data in (b'',line*128):
            with self.assertRaises(ValueError):
                p.read_block(data,1,1)
