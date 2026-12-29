"""Cross-check the restricted-history observer and paired denominators."""
import csv
import json
import unittest

from ...theory import exact
from .. import run as primary
from .analysis import differ,mechanism
from .run import HERE


def read(name,folder=HERE):
    with (folder/name).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


class BehavioralTests(unittest.TestCase):
    def test_fixed_rule(self):
        target = 878175086299854945
        clean = target^(1<<33)
        self.assertEqual(exact.classify(clean),1)
        self.assertFalse(differ(clean,target,True))
        self.assertTrue(differ(target^(1<<13),target,True))

    def test_gap_and_sign(self):
        g = 878175086299854945
        self.assertEqual(mechanism(g^(1<<13),g),'gap')
        self.assertFalse(differ(g^(1<<13),g,False))
        self.assertEqual(mechanism(g^(1<<12),g),'within')
        self.assertTrue(differ(g^(1<<12),g,False))
        # A change in the blank action counts as an action edit in the plan.
        # It cannot change a choice on a sequence consisting entirely of food.
        self.assertEqual(mechanism(g^2,g),'within')
        self.assertFalse(differ(g^2,g,False))


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads((HERE/'results.json').read_text())
        cls.fixed=read('fixed.tsv')

    def test_entry_checks(self):
        for label,folder in [('old',primary.HERE),('new',HERE)]:
            assigned=read('origins.tsv',folder)
            self.assertEqual(len(assigned),1024)
            keys={r['id']:r for r in assigned if int(r['entrant'])}
            cases=[r for r in self.fixed if r['scheme']==label]
            self.assertEqual({r['id'] for r in cases},set(keys))
            for r in cases:
                member=keys[r['id']]
                p=int(member['parent_word'],16)
                m=int(member['mutant_word'],16)
                self.assertEqual((p^m).bit_count(),1)
                self.assertEqual(exact.classify(m),2)
                self.assertEqual(exact.classify(p),int(r['parent_class']))
                self.assertEqual(int(r['pairs']),32)
                self.assertEqual(int(r['control_pairs'] or 0),32 if r['parent_class']=='1' else 0)
                self.assertEqual(int(r['fixed_diff']),int(differ(p,m,True)))

    def test_reproductive_contrast(self):
        panel=read('outcomes.tsv')
        stats=self.data['unrestricted']
        self.assertEqual(stats['matched_lines'],3072)
        for q in (1,8):
            group=[r for r in panel if r['starts']=='balanced' and int(r['q'])==q]
            self.assertEqual(len(group),stats['entrants'])
            gain=sum(int(r['exact_births'])-int(r['copy_births']) for r in group)
            effect=stats['primary']['contrasts'][str(q)+'_births']
            self.assertEqual(effect['estimate'],round(gain/(32*len(group)),7))

    def test_fixed_parent_accounting(self):
        for name,label in [('duplicated','old'),('unrestricted','new')]:
            cases=[r for r in self.fixed if r['scheme']==label and r['parent_class']=='1']
            totals=self.data[name+'_controls']
            self.assertEqual(len(cases),totals['fixed_parents'])
            for col in ('pairs','unequal','unequal_births','unequal_family','control_unequal'):
                self.assertEqual(sum(int(r[col]) for r in cases),totals[col])

    def test_action_partition(self):
        for label,folder in [('old',primary.HERE),('new',HERE)]:
            by_id={r['id']:r for r in read('origins.tsv',folder)}
            exceptions=[r for r in self.fixed if r['scheme']==label and
                        (r['group']=='within')!=(r['signed_diff']=='1')]
            self.assertTrue(all(int(by_id[r['id']]['bit']) in (1,4,7,10) for r in exceptions))
            for r in self.fixed:
                if r['scheme']==label and r['parent_class']=='1':
                    self.assertEqual(r['copy_births'],r['control_copy_births'])
                    self.assertEqual(r['copy_family'],r['control_copy_family'])
