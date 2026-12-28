import unittest

from . import witness


class Witness(unittest.TestCase):
    def test_selected_examples(self):
        rows, _, truth = witness.run()
        self.assertEqual(len(rows), 6)
        self.assertEqual([r['seed'] for r in rows if r['screen']], [12014])
        self.assertEqual(truth.count(b'\n'), 23767)

    def test_modes(self):
        for state in (41, 43):
            self.assertEqual(witness.actions(state, 84), '0055')
        for state in (113, -29):
            self.assertEqual(witness.actions(state, 84), '5500')
        self.assertEqual(witness.actions(0, 0), '0000')
