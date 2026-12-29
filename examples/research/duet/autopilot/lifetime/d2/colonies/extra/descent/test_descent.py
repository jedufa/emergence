"""Small causal controls. Use the independent replay for the complete birth graph."""
import json
import unittest

from . import audit as a


class TestDescent(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((a.HERE/'ancestry.json').read_bytes())

    def test_exact_and_reversions(self):
        self.assertIsNone(a.deviation(a.GENOME))
        for bit, example in ((33,'ab.a'), (13,'a.a'), (37,'Aa.a'), (57,'A.b.a')):
            self.assertEqual(a.deviation(a.GENOME^(1<<bit)), example)
        self.assertEqual(a.deviation(self.data['founder']), 'aba')

    def test_readout_and_epistasis(self):
        g = self.data['founder']
        for generation,tick,bit in self.data['edits']:
            g ^= 1 << bit
            if generation in (10,404):
                self.assertEqual(bit,33)
                self.assertEqual(a.deviation(g) is None,generation==404)
        self.assertEqual(g,a.GENOME)
        self.assertEqual(a.family(self.data['founder'],g)['passing_masks'],[4095])

    def test_integrity(self):
        a.validate(self.data)
        self.assertEqual([x['generation'] for x in self.data['transitions']], [404,430,501,502,908])
        self.assertEqual(self.data['observed']['first_difference'],{})
        self.data['life'][4][4] ^= 1
        with self.assertRaises(ValueError):
            a.validate(self.data)

    def test_lineage_tamper(self):
        del self.data['edits'][0]
        with self.assertRaises(ValueError):
            a.validate(self.data)
