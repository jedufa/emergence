"""Small adversarial and deterministic checks, independent of large population runs."""
import tempfile
import unittest
from pathlib import Path
from subprocess import check_output
from . import census as c, generate as g


class CensusTests(unittest.TestCase):
    def test_exact_paired(self):
        self.assertEqual(c.compare({2,3,4},{2},4),dict(wins=2,losses=0,ties=2,p=.5))
        self.assertEqual(c.compare(set(),set(),512)['p'],1.)
        self.assertEqual(c.paired(64,0,512)['p'],2**-63)

    def test_candidate(self):
        for genome in (914142309585533025,1129453139027559180):
            self.assertEqual(c.stage(genome,1),3)
            self.assertEqual(c.stage(genome,0),0)
        self.assertNotEqual(c.stage(467577862810277985,1),3)

    def test_tamper(self):
        line=(g.HERE/'ledger'/'6000000.txt').read_text().splitlines()[0]
        self.assertEqual(c.decode(line)['id'],6000000)
        for pos in (4,5,6,9,13,16,17):
            bad=line.split()
            bad[pos]='999999999'
            with self.assertRaises(ValueError):
                c.decode(' '.join(bad))
        with self.assertRaises(ValueError):
            c.decode(line+' '+line.split()[-1])

    def test_two_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=['6000000','6000001']
            a,b=(check_output([g.build(Path(tmp),alt),*args]) for alt in (False,True))
            self.assertEqual(a,b)
            saved=(g.HERE/'ledger'/'6000000.txt').read_bytes()
            self.assertEqual(a,b''.join(saved.splitlines(keepends=True)[:18]))
