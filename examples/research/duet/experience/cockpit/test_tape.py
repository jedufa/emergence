"""Offline tape integrity and wrapping checks."""
from pathlib import Path
from struct import pack
import sys
import unittest
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.cockpit import replay as r


class TapeTest(unittest.TestCase):
    def test_tape(self):
        frame=pack("<4H4H3H2H",135,1,1,1,257,105,30,0,257,18,19,94,1000)
        data=r.decode(r.encode(frame))
        self.assertEqual(data,frame)
        self.assertEqual(list(r.blocks(data)),[(135,((257,105,30,0),),((257,18,19),),((94,1000),))])
        for bad in (frame[:-1],frame[:3],frame+frame[:8],pack("<4H",1,513,0,0)+bytes(513*8)):
            with self.assertRaises(ValueError):
                list(r.blocks(bad))
        with self.assertRaises(zlib.error):
            r.decode(r.encode(frame)[:-2])

    def test_wrap(self):
        self.assertTrue(r.adjacent(0,31))
        self.assertTrue(r.adjacent(0,992))
        self.assertFalse(r.adjacent(31,32))
        self.assertFalse(r.adjacent(0,0))
        self.assertFalse(r.adjacent(0,33))


if __name__=="__main__":
    unittest.main()
