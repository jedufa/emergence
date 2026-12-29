from copy import deepcopy
import unittest
from . import session as s


class Session(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=s.v.v.verify()

    def test_accounting(self):
        item=self.data['fresh_marks']
        self.assertEqual(s.count([item])['assignments'],16384)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            s.count([item,item])
        other=deepcopy(self.data['wf_links'])
        other[1]['engine_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'different engine'):
            s.count([item,other])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            s.count([self.data['exception']])

    def test_session(self):
        z=s.report(self.data,False)
        self.assertEqual(z['total']['panels']+len(z['missing']),21)
        incomplete=dict(self.data)
        del incomplete['wc_links']
        with self.assertRaisesRegex(ValueError,'unobserved'):
            s.report(incomplete)
        if (s.HERE/'session.json').exists():
            self.assertEqual(s.report(self.data),s.v.v.read(s.HERE/'session.json'))


if __name__=='__main__':
    unittest.main()
