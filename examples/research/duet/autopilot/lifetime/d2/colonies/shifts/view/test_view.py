"""The life shown in the public explanation is the recorded one."""
import unittest
from .render import render, payload


class TestView(unittest.TestCase):
    def test_records(self):
        d=payload()
        self.assertEqual(len(d['wild']['steps']),316)
        self.assertEqual([x['benefit'] for x in d['wild']['episodes']],[7,9,7,7])
        self.assertEqual(d['kept'],[11742,3829])
        self.assertEqual(d['old'],[10303,3374])
        self.assertEqual(d['draws'],[17,81,0])
        for run in d['native']['runs']:
            self.assertEqual([x['gap'] for x in run['steps'] if 'edit' in x],list(range(1,13)))
        html=render(d)
        self.assertNotIn('/*EVIDENCE*/',html)
        self.assertNotIn('https://',html)
        self.assertIn('163135',html)
