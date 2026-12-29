"""Every declaration and classification refers to the same paired source population."""
import json
import unittest
from . import check as study
from ..theory import exact


class ConfirmationTest(unittest.TestCase):
    def test_driver(self):
        self.assertIn('enabled!=3 && mutate',study.g.driver())
        with self.assertRaises(ValueError):
            study.g.edit('x x','x','y')

    def test_paired_contrasts(self):
        data=json.loads((study.g.HERE/'results.json').read_text())
        self.assertFalse(data['initial_exact_unrestricted'])
        groups=data['groups']
        for k,r in groups.items():
            self.assertEqual(r['assigned'],1024)
            self.assertTrue(set(r['exact'])<=set(r['clean'])<=set(r['paired']))
            self.assertTrue(set(r['exact'])<=set(r['exact_pool']))
            self.assertLessEqual(len(r['exact_pool']),r['occupied'])
            self.assertEqual(sum(r['guess'].values()),len(r['exact']))
        self.assertEqual(study.compare(groups,True),data['contrasts'])
        self.assertEqual(sum(v['adjusted_p']<.05 for v in data['contrasts'].values()),4)

    def test_known_individual(self):
        v=878175086299854945
        self.assertEqual(study.audit(v),exact.TOGGLE)
        self.assertTrue(exact.universal(v,study.initial(v)))
        self.assertNotEqual(study.audit(v^(1<<13)),exact.TOGGLE)
