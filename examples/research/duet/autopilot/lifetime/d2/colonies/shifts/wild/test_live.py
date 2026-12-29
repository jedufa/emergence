"""Live endpoint accounting, case verification and deliberate corruption."""
import json
import unittest
from . import analyze as a
from . import traces as t


class LiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=a.saved()
        cls.results=json.loads((a.HERE/'results.json').read_text())
        cls.replay=json.loads((a.HERE/'replay.json').read_text())

    def test_every_pool(self):
        for r in self.rows:
            a.validate(r)
        self.assertEqual(list(range(a.g.START,a.g.END)),[r['id'] for r in self.rows])
        self.assertEqual(a.summary(self.rows,self.replay['replay_sha256']),self.results)
        self.assertEqual(self.results['all']['pools']['both'],self.replay['cases'])
        self.assertEqual(self.results['all']['totals']['alive'],18725)
        self.assertNotIn('rand(',t.driver())

    def test_no_double_count(self):
        r=next(r for r in self.rows if r['both'])
        for key in ('eligible','acquired','positive','before_offer_displaced','positive_gain','died'):
            with self.assertRaises(ValueError):
                a.validate(dict(r,**{key:r[key]+1}))

    def test_case(self):
        c=self.replay['first_by_pool_id']
        r=next(z for z in self.rows if z['both'])
        events=[[c['pool'],c['serial'],x['tick'],int(c['genome']),x['state'],x['energy_before'],
                 x['cue'],x['paying'],x['mode'],int(x['action']=='gather'),x['delta']] for x in c['steps']]
        self.assertEqual(t.parse(r,events),c)
        self.assertEqual([x['benefit'] for x in c['episodes']],[7,9,7,7])
        events[12][-1]+=1
        with self.assertRaises(ValueError):
            t.parse(r,events)
