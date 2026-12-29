"""One-bit proposal weighting and independent checks of active destinations."""
import json
import unittest
from . import neighbors as n, report as f


class NeighborTests(unittest.TestCase):
    def test_change_space(self):
        for action in (0,1,3,4,6,7):
            code=str(action)*8+'0'*48
            for site in range(168):
                changed=n.propose(code,site)
                digit,bit=divmod(site,3)
                after=int(code[digit])^(1<<bit)
                if digit<8 and after in (2,5):
                    self.assertEqual(changed,code)
                else:
                    self.assertEqual(changed[:digit]+changed[digit+1:],code[:digit]+code[digit+1:])
                    self.assertEqual(int(changed[digit]),after)

    def test_all_deposited_parents(self):
        for directory in (f.HERE,f.HERE/'repeat'):
            data=json.loads((directory/'neighbors.json').read_text())
            self.assertEqual(data['proposals'],168*len(data['cases']))
            for item in data['cases'].values():
                x,y=item['code'],item['common']
                self.assertEqual(f.l.archive.machine(x,False)[:4],f.l.archive.machine(y,True)[:4])
                self.assertEqual(x[:8]+x[32:],y[:8]+y[32:])
                self.assertEqual(len(item['rejected']),8)
                group=item['rejected']+item['shared']+item['extra']
                self.assertEqual(len(set(group)),len(group))
                for site in item['extra']:
                    self.assertTrue(site%3==2 and 24<=site<96)
                    self.assertEqual(n.full(n.propose(x,site),True),1)
                    self.assertEqual(n.full(n.propose(y,site),False),0)
