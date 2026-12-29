"""Reconcile repeated probes with decisions and validate parental role separation."""
import csv
import io
import json
import unittest
from . import measure as m, debit


class Parentage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads((m.HERE/'summary.json').read_bytes())
        cls.paths=json.loads((m.HERE/'descent.json').read_bytes())
        cls.fees=json.loads((m.HERE/'debit.json').read_bytes())

    def test_summary(self):
        for label in ('focus','others'):
            block=self.data[label]
            self.assertEqual(block['0']['changed']['probes']+block['tied'],block['all_probes'])
            for i,j in zip(m.CUTS,m.CUTS[1:]):
                for k,v in block[str(j)].items():
                    self.assertLessEqual(v['probes'],block[str(i)][k]['probes'])
                    self.assertGreaterEqual(v['longest'],j)
        for key,row in self.data['archives'].items():
            c=row['coverage']
            self.assertEqual(c['eligible'],c['merged']+c['ended']+c['switched'])
            self.assertLessEqual(c['physical'],c['switched'])
            self.assertEqual(row['parents'],len(self.paths['stale'].get(key,{}).get('pairs',[])))

    def test_no_shadow_child(self):
        with (m.HERE/'parents.csv').open() as source:
            records=list(csv.DictReader(source))
        real=set()
        for row in records:
            e=m.E(*(int(row[k]) for k in m.E._fields))
            self.assertEqual(m.delay(e),int(row['delay']))
            self.assertTrue(e.lead and e.gap and m.effect(e))
            if e.child:
                real.add((int(row['seed']),e.uid,e.child))
        traced={(int(seed),r['parent'],r['child']) for seed,x in self.paths['stale'].items()
                for r in x['pairs']}
        self.assertEqual(real,traced)

    def test_duplicates(self):
        e=m.E(9,57620,19,5,3,65,60,0,5,7,9,0,0,0,1,1,10,0,1,0,61,65,0,5)
        tally=m.blank()
        writer=csv.writer(io.StringIO())
        group=[e,e._replace(start=5)]
        archive=dict(seed=1,first_child=10,donors=[[18,6]])
        self.assertEqual(m.score(archive,group,tally,writer),(2,1,{(9,10)}))
        self.assertEqual(tally['6']['actual_parent']['events'],1)
        with self.assertRaisesRegex(ValueError,'duplicate reading'):
            m.score(archive,[e,e],m.blank(),writer)
        with self.assertRaisesRegex(ValueError,'parenthood'):
            m.validate(e._replace(shadow=10),9,2,72000)

    def test_debit_census(self):
        for k in ('eligible','switched','unchanged','ties'):
            self.assertEqual(self.fees['all'][k],self.fees['pure'][k]+self.fees['combined'][k])
        block=self.fees['pure_without_174174']['strict']
        self.assertEqual(block['83']['all']['actors'],47)
        self.assertEqual(block['6']['actual_parent']['decisions'],2)
        self.assertEqual(block['6']['copy_parent']['decisions'],1)


if __name__=='__main__':
    unittest.main()
