"""Recompute both predeclared physical tests and the zero-hit mechanism result."""
import unittest

from . import audit, paired, run as r
from .expansion import causal
from .expansion.ledger import targets
from .replication import assess, contrast
from .subjects_audit import length


class Replication(unittest.TestCase):
    data = r.HERE/'data/replication'

    def test_matched(self):
        results = assess.assess(self.data)
        self.assertEqual(results, r.assist.load(self.data/'physical.json'))
        self.assertEqual(results['assigned'],64)
        self.assertEqual(results['comparisons']['rapid_minus_static']['losses'],16)
        self.assertEqual(results['comparisons']['combined_minus_baseline']['wins'],16)

    def test_strict(self):
        path = self.data/'contrast'
        result = contrast.check(self.data,path)
        self.assertEqual(result, r.assist.load(path/'audit.json'))
        self.assertEqual(result['hits'],[])
        self.assertEqual(result['entrants'],8)
        self.assertEqual(len(result['sampled_first']),5)
        self.assertEqual(result['placements']['latest']['occupied'],0)
        self.assertEqual(result['placements']['two']['occupied'],2)
        records = {('s',s,k):dict(active=int(k in ('replay','only_row','other_without_gain')))
                   for s in (0,1) for k in contrast.TRIALS}
        self.assertTrue(contrast.hit(records,'s'))
        records['s',1,'silent_row']['active']=1
        self.assertFalse(contrast.hit(records,'s'))

    def test_two_readings_any_rows(self):
        b = [0]*length(4)
        b[length(1)]=1
        b[length(3)]=-1
        b[length(3)+2]=1
        b[length(3)+11]=1
        self.assertEqual(targets(b,4),8)
        for k in (length(1)+9,length(1)+11,length(3)+9,length(3)+13,length(3)+15):
            b[k]=1
            self.assertEqual(targets(b,4),0)
            b[k]=0
        b[length(3)+11]=-1
        self.assertEqual(targets(b,4),0)

    def test_exploratory_wider_intervention(self):
        for name, survivor in [('discovery','1141044428'),('replication','1150340351')]:
            path = self.data.parent/name/'wide'
            result = causal.verify(self.data.parent, name, 'wide', path)
            self.assertEqual(result, r.assist.load(path/'audit.json'))
            self.assertEqual(result['hits'], [survivor])
            other = r.assist.load(path/'alt-receipt.json')
            for table in causal.FILES:
                self.assertEqual(r.digest(path/table), other[table])

    def test_disabled_against_recurrence_archive(self):
        rows = audit.rows(self.data.parent/'verification/verification.csv')
        disabled = [x for x in rows if x['arm']=='baseline']
        self.assertEqual([x['seed'] for x in disabled], ['2936001787','2937091394'])
        archive = audit.rows(r.HERE.parent/'experience/duplication/recurrence/data/panel.csv')
        for x in disabled:
            with self.subTest(seed=x['seed']):
                ref, = (y for y in archive if y['seed']==x['seed'])
                self.assertEqual((x['period'],x['field'],ref['arm']), ('0','0','self'))
                paired.physical(x)
                for key in ('prefix_sha256','entry_sha256','entry_prior_sha256',
                            'normal_sha256','normal_prior_sha256','at2400','at4800'):
                    self.assertEqual(x[key],ref[key],key)
                for key in ('ticks','decisions','births','paid'):
                    self.assertEqual(int(x[key]),int(ref[key])+int(ref['normal_'+key]),key)
                for key, original in (('entry_active','active'),('active','normal_active'),
                                      ('challenge_ticks','normal_ticks'),('challenge_births','normal_births'),
                                      ('sampled','replay_checks'),('lag7_changes','action_delta')):
                    self.assertEqual(x[key],ref[original],key)

    def test_recovery(self):
        result = r.assist.load(self.data.parent/'verification/recovery.json')
        self.assertEqual(result['joins'],[1,1,3,3])
        self.assertNotEqual(result['main']['binary'],result['alt']['binary'])
        for k in ('control','mixed'):
            paired.physical(result[k])
            self.assertTrue(result[k]['entry_active'])
            self.assertTrue(result[k]['state3_sha256'])
        rows = audit.rows(self.data.parent/'discovery/structure/structure.csv')
        ref, = (x for x in rows if x['seed']=='1141044428' and x['layout']=='rotating_scattered')
        for key in ('seed','field','prefix_sha256','entry_sha256','entry_prior_sha256',
                    'normal_sha256','normal_prior_sha256','ticks','active','births','decisions',
                    'paid','risk','gathers','earned','lost','challenge_ticks','challenge_births'):
            self.assertEqual(str(result['control'][key]),ref[key],key)
        # The 57,600-tick rotation changes the seasonal map only at challenge entry.
        rows = audit.rows(self.data.parent/'verification/verification.csv')
        seasonal, = (x for x in rows if x['period']=='8192' and x['arm']=='combined')
        for key in ('seed','field','prefix_sha256','entry_sha256','entry_prior_sha256'):
            self.assertEqual(str(result['mixed'][key]),seasonal[key],key)
        self.assertNotEqual(result['mixed']['normal_sha256'],seasonal['normal_sha256'])
