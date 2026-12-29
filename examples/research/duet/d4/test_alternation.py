"""Recheck all maps for the alternating-state diagnostic."""
import unittest

from . import alternation as a, audit, run as r


class Alternation(unittest.TestCase):
    def test_all_shifts_and_rescues(self):
        path=r.HERE/'data/alternation'
        outcome=a.check(path)
        self.assertEqual(outcome,r.assist.load(path/'audit.json'))
        self.assertEqual(outcome['initial'],[512,87,0])
        self.assertEqual(outcome['cases'],512)
        self.assertEqual(outcome['exposed']['intact']['survived'],[16])
        self.assertEqual(outcome['other']['intact']['survived'],[9])
        self.assertEqual(len(outcome['other']['last_4']['rescued']),5)
        primary=r.assist.load(path/'receipt.json')
        other=r.assist.load(path/'alt-receipt.json')
        for k in ('driver','design','results','parent','entry'):
            self.assertEqual(primary[k],other[k])
        self.assertNotEqual(primary['binary'],other['binary'])
        table={(x['offset'],x['trial']):x for x in audit.rows(path/'copies.csv')}
        for i in map(str,range(32)):
            x=table[i,'lag7']
            self.assertEqual([x[k] for k in ('first','before','after')],['0','0','5'])
            for k in ('sha256','prior'):
                self.assertEqual(table[i,'positive'][k],table[i,'last_1'][k])
                self.assertEqual(table[i,'difference'][k],table[i,'last_2'][k])
