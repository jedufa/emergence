import json
import unittest
from . import run as r


class GapTest(unittest.TestCase):
    def test_orders(self):
        full=12+64*1424
        # A first blank writes state one and a second returns to zero.
        self.assertEqual(r.classify(full),'retain')
        self.assertEqual(r.classify(full ^ (1<<8) ^ (1<<14)),'toggle')
        self.assertEqual(r.classify(-1),'absent')

    def test_archive(self):
        self.assertEqual(r.report(r.HERE/'pools.csv'),json.loads((r.HERE/'results.json').read_text()))
