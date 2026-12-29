"""Accounting and intervention tests for the long branches."""
import json
from pathlib import Path
import tempfile
import unittest
from . import read as d, assay, generate as g
from .boundary import check as boundary


class ExpansionTests(unittest.TestCase):
    def test_exact_parity(self):
        for start in range(4):
            rows,dest=d.parity.reference(start)
            value=''.join(map(str,rows+dest))
            self.assertTrue(d.exact(value))
            for state in range(8):
                for cue in range(3):
                    self.assertLess(max(d.machine(value,0)[state][cue]),4)
            self.assertFalse(d.exact('0'+value[1:]))

    def test_gate_and_conservation(self):
        text=(g.HERE/'ledger'/'8000000.txt').read_text().splitlines()
        line=next(t for t in text if t.startswith('b ') and int(t.split()[6])>0)
        row=d.branch(line)
        self.assertIn(row['active'],(0,1))
        for field in ('finish','born','initial','takes'):
            with self.subTest(field),self.assertRaises(ValueError):
                cells=line.split()
                at=1+d.FIELDS.index(field)
                cells[at]=str(int(cells[at])+1)
                d.branch(' '.join(cells))

    def test_two_arithmetic_paths(self):
        with tempfile.TemporaryDirectory() as work:
            self.assertEqual(boundary.verify_arithmetic(Path(work)),8*6*3*2*2*48*8)

    def test_warm_pending_at_copy(self):
        from .boundary.check import prefix,OUTPUT
        import subprocess
        outputs=[]
        with tempfile.TemporaryDirectory() as work:
            for early in (False,True):
                text=prefix(g.driver(early))+OUTPUT
                text=text.replace('auto [pop,live]=simulate(id,1,1);','''World pop{};
                int live=256;
                for(int i=0;i<256;i++) {
                    int s=i&1?1:-1,rule=(i>>1)&1;
                    bool gap=i&4;
#ifdef EARLY
                    if(rule && gap) s=-s;
#endif
                    pop[i]={duplicate(1,4,0),s,rule,i%4,64,gap};
                }''')
                path=Path(work)/'fixture.cpp'
                path.write_text(text)
                exe=g.g.base.build(Path(work),early,path)
                outputs.append(subprocess.check_output([exe,'0','1']))
        self.assertEqual(outputs[0],outputs[1])
        self.assertEqual(len(outputs[1].splitlines()),256)

    def test_balanced_pairs(self):
        x=json.loads((g.HERE/'results.json').read_text())
        y=json.loads((g.HERE/'heldout.json').read_text())
        self.assertEqual(x['sha256'],y['ledger'])
        self.assertEqual(x['occupied_initial'],447)
        for key in ('00','01','10','11'):
            self.assertEqual(y['probes'][key]['drawn'],447)
        for noise in (0,1):
            tapes=list(assay.generate(noise))
            self.assertEqual(len(tapes),64)
            for i in range(0,len(tapes),4):
                for items in zip(*tapes[i:i+4],strict=True):
                    self.assertEqual(len({t[0] for t in items}),1)
                    self.assertEqual(sum(t[1] for t in items),2 if items[0][0] else 0)
