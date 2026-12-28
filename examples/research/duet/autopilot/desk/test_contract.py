"""Reviews are evidence-linked drafts. They cannot change running tasks."""
from copy import deepcopy
from pathlib import Path
import tempfile,unittest
from .contract import load,history,create,estimate,decode,digest,brief

class Contract(unittest.TestCase):
    def setUp(self):
        self.book=load()
        self.id=self.book['book']['cases'][0]['id']
        self.draft=create(self.book,self.id,'propose','Try four matched contexts.',4)
    def test_revision_and_price_are_authoritative(self):
        self.assertFalse(estimate(self.book,self.draft)['scheduled'])
        for bad in ({'case':'other'},{'revision':'old'},{'groups':True},{'groups':0},
                    {'groups':33},{'groups':1.5},{'action':'launch'},{'action':'park'},
                    {'operation':'shell'},{'command':'123'},{'authorized':True},{'note':' '},
                    {'note':'x'*1201},{'previous':'yesterday'}):
            with self.subTest(bad=list(bad)),self.assertRaises(ValueError):
                estimate(self.book,{**self.draft,**bad})
    def test_conflict_retry_and_append(self):
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)/'journal'
            first=history(self.book,folder,self.draft)
            self.assertEqual(history(self.book,folder,self.draft),first)
            other=create(self.book,self.id,'narrow','Narrow the claim.')
            with self.assertRaises(ValueError): history(self.book,folder,other)
            other['previous']=first['receipt']['id']
            second=history(self.book,folder,other)
            self.assertEqual(history(self.book,folder)['latest'][self.id],second['receipt']['id'])
            self.assertEqual(len(history(self.book,folder)['events']),2)
            self.assertEqual(second['receipt']['branches'],0)
    def test_reject_duplicate_properties(self):
        with self.assertRaises(ValueError): decode('{"a":1,"a":2}')
    def test_scope_and_booking(self):
        self.assertEqual(len(brief(self.book,2)['entries']),2)
        for tag in ('narrow','park','instrument'):
            d=create(self.book,self.id,tag,'human choice')
            self.assertEqual(estimate(self.book,d)['challenge_tick_ceiling'],0)
if __name__=='__main__': unittest.main()
