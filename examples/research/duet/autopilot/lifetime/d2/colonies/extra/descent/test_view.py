"""Recount the decisions embedded in the offline replay."""
import json
import unittest

from . import view


class TestReplay(unittest.TestCase):
    def test_return_choices(self):
        rows = view.records()
        self.assertEqual(len(rows), 82)
        self.assertEqual([r[0] for r in rows], list(range(65455, 65537)))
        returns = [row for row in rows if row[-1] is not None]
        self.assertEqual(len(returns), 9)
        self.assertEqual(sum(r[5] == (r[1] == r[2]) for r in returns), 8)
        self.assertEqual(sum(r[-1] == (r[1] == r[2]) for r in returns), 1)
        self.assertTrue(all(r[1] and r[5] != r[-1] for r in returns))
        self.assertFalse(any(r[2] for r in rows if not r[1]))

    def test_self_contained(self):
        html = view.render()
        self.assertNotIn('D2_DATA_HERE', html)
        self.assertEqual(html.count(json.dumps(view.records(), separators=(',', ':'))), 1)
        self.assertNotIn('<script src=', html)
