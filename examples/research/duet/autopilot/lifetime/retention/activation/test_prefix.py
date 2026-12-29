"""Recompute the selected transfers from their complete recorded reading prefixes."""
import csv
import json
import unittest

from . import age, decisions as d, prefix, run
from .cohort import HERE, b, digest, r


def load_moments():
    with (HERE/'moments.csv').open() as stream:
        for x in csv.DictReader(stream):
            def seq(name):
                return tuple(map(int,x[name].split()))
            step = d.Step(int(x['action']),int(x['energy']),seq('state'),seq('base'),seq('scores'))
            m = prefix.Moment(int(x['uid']),int(x['tick']),step,seq('readings'),seq('children'))
            if int(x['choice'])!=m.key[1]:
                raise ValueError('choice index')
            yield m


class Witness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE/'prefix.json').read_bytes())
        cls.extra = json.loads((HERE/'age.json').read_bytes())
        cls.rows = r.decode(tuple(cls.report['pair']))
        cls.moments = {m.key:m for m in load_moments()}

    def test_hashes(self):
        for name,value in self.report['hashes'].items():
            self.assertEqual(value,digest((HERE/name).read_bytes()))
        self.assertEqual(self.report['plan'],digest((HERE/'PREFIX.md').read_bytes()))
        self.assertEqual(self.extra['matching_plan'],self.report['plan'])
        self.assertEqual(self.extra['plan'],digest((HERE/'AGE.md').read_bytes()))
        self.assertEqual(self.report['native'],json.loads((HERE/'summary.json').read_bytes())['native'])

    def test_readings(self):
        archive = json.loads(r.source.SOURCE.read_bytes())
        pairs = b.f.ancestry(archive)[0]
        members = {x['uid']:x for x in run.load('members.csv')}
        for m in self.moments.values():
            self.assertEqual(b.f.pair_key(pairs[m.uid]),tuple(self.report['pair']))
            self.assertNotEqual(m.uid,b.UID)
            row = members[m.uid]
            self.assertEqual(m.tick,row['birth']+m.key[1])
            self.assertEqual(bool(m.children),m.key[1] in run.report.clock(row,False)[1])
            step = m.step
            h,scores = r.direct(pairs[m.uid],list(m.readings),0,step.base)
            self.assertEqual(b.f.mechanism.linear(list(m.readings),5)[-1],h)
            self.assertEqual((h,tuple(scores),scores.index(max(scores))),
                             (step.state,step.scores,step.action))

    def test_two_way(self):
        records = run.load('transfers.csv')
        self.assertEqual(len(records),22)
        for rec in records:
            a = self.moments[rec['left'],rec['left_choice']]
            c = self.moments[rec['right'],rec['right_choice']]
            self.assertTrue(prefix.contrast(self.rows,a,c)['transfer'])
            self.assertEqual(rec,prefix.details(self.rows,a,c))
        for x in self.report['counts']:
            if x['group']!='nonfocal':
                continue
            hits = [h for h in records if h['common']>=x['depth'] and
                    min(h['left_choice'],h['right_choice'])>x['depth']+1]
            self.assertEqual(len(hits),x['transfer'])
            self.assertEqual(sum(h['fifth'] for h in hits),x['fifth'])
            self.assertEqual(max((h['common'] for h in hits),default=0),x['longest'])
        self.assertEqual(sum(h['parity'] for h in records),self.extra['equal_parity'])
        self.assertEqual(sum(h['distinct_values']>1 for h in records),self.extra['varying'])

    def test_age(self):
        for x in self.extra['counts']:
            self.assertEqual(2*x['pairs'],x['directions'])
            result = x.get('first') or x.get('closest')
            if result:
                receiver = self.moments[tuple(result['recipient'])]
                source = self.moments[tuple(result['donor'])]
                self.assertGreaterEqual(prefix.suffix(receiver.readings,source.readings),x['depth'])
                for k,v in age.direction(self.rows,receiver,source).items():
                    self.assertEqual(result[k],v)
            if x['gate']=='age':
                events = x.get('equal_age_examples',[])
                self.assertEqual(len(events),x['concordant'])
                for a,c in events:
                    self.assertEqual(a[1],c[1])
                    left,right = self.moments[tuple(a)],self.moments[tuple(c)]
                    self.assertGreaterEqual(prefix.suffix(left.readings,right.readings),x['depth'])
                    self.assertTrue(age.direction(self.rows,left,right)['concordant'])
                    self.assertFalse(age.direction(self.rows,right,left)['concordant'])
        self.assertEqual(self.extra['counts'][0]['pairs'],2473)
        self.assertEqual(self.extra['counts'][0]['concordant'],3)
