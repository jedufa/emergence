"""Small signed carrier examples and exposure controls for companion interventions."""
from pathlib import Path
from struct import pack, pack_into
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import vote


def frame(rise,fall,gap):
    # A, A-B, C-A, B-A. Sign reversal can remove membership or switch orientation.
    a=vote.a
    raw=bytearray(a.t.NATIVE_BYTES)
    pack_into("<I",raw,31936,1)
    pack_into("<Q",raw,32000,300)
    genes=dict.fromkeys(a.t.layout(4),0)
    genes.update({("input",0):1,("input",1):1,("edge",1,0):-1,
                  ("input",2):-1,("edge",2,0):1,("edge",2,1):-1,
                  ("input",3):-1,("edge",3,0):1,
                  ("motor",1,0):rise,("motor",2,0):gap,("motor",3,0):fall})
    raw+=pack(f"<i{len(genes)}b",4,*genes.values())+pack("<i",0)+bytes(16)
    raw+=pack("<8i",9,1,1,-1,3,9,8,10)+bytes(16)
    return raw


class CompanionTests(unittest.TestCase):
    def test_exact_orientations_and_overlap(self):
        for weights,expected in [((1,1,1),(1,1,1,1)),((1,0,1),(1,1,0,1)),
                                 ((-1,0,1),(1,0,1,1)),((0,0,1),(1,0,0,0)),
                                 ((1,1,-1),(0,0,0,0)),((1,1,0),(0,0,0,0))]:
            self.assertEqual(vote.classify(frame(*weights)),expected)

    def test_exposure_accounting(self):
        rows=[[""]*6+["10","11","0"]]
        table={("third",1):dict(altered=5,decisions=20)}
        self.assertEqual(vote.counters(rows,table,1)["exposed"],10)
        for counters in [["4","11","0"],["9","8","0"],["21","23","0"],["10","11","1"]]:
            with self.assertRaises(ValueError):
                vote.counters([[""]*6+counters],table,2)


if __name__=="__main__":
    unittest.main()
