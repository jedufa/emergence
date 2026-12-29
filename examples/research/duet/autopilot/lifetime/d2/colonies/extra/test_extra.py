import json
import unittest
from . import run as r, mixed


class Duplication(unittest.TestCase):
    def test_control(self):
        g=r.control()
        self.assertEqual(r.orientation(g,1,mixed.ALL),1)
        self.assertTrue(mixed.universal(g,3,1))
        self.assertFalse(r.orientation(g,0))
        self.assertFalse(mixed.universal(g,1,1))
        self.assertFalse(r.orientation(0,1))

    def test_witness(self):
        g=467577862810277985
        self.assertTrue(mixed.universal(g,3,-1))
        self.assertFalse(mixed.universal(g,3,1))
        self.assertFalse(r.orientation(g,0))
        for bit in (17,33):
            self.assertFalse(r.orientation(g^(1<<bit),1,mixed.ALL))

    def test_initial(self):
        d=json.loads((r.HERE/'results.json').read_text())
        self.assertEqual(json.loads(json.dumps(r.report(r.HERE/'residents.txt'))),d)
        self.assertEqual(d['65536']['masked']['carriers_present'],0)

    def test_complete_recount(self):
        d=json.loads((r.HERE/'mixed.json').read_text())
        self.assertEqual(json.loads(json.dumps(mixed.report())),d)
        self.assertEqual(d['mixed']['65536']['active']['draws'],{'5000345':467577862810277985})
