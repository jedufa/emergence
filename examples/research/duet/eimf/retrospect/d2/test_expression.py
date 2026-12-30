"""Check the direct product search against the historical graph census."""
import shutil
import unittest
from unittest.mock import patch

from . import expression as ex
from . import census


class Expression(unittest.TestCase):
    def test_invalid_inputs(self):
        for args in ((7001023, 2), (0, 0), (6000000, None)):
            with self.assertRaises(ValueError):
                ex.build(*args)
        with self.assertRaises(ValueError):
            ex.build(jobs=False)
        with patch.object(ex, "HEADER", "0"*64):
            self.assertEqual(ex.build(7000984, 1)["reason"], "PARITY_FAILED")
        with self.assertRaises(ex.Unavailable):
            ex._decode(1, b"x\n", {1: "not a census"})

    @unittest.skipUnless(shutil.which("c++"), "four-row replay requires C++17")
    def test_disjoint_categories(self):
        result = ex.build(7000984, 1, details=True)
        totals = result["totals"]
        self.assertEqual(totals["edits"], 48848)
        self.assertEqual(totals["gains"], 27087)
        self.assertEqual(totals["changed"], 15188)
        self.assertEqual(totals["groups"]["free_only"]["edits"], 974)
        self.assertEqual(totals["groups"]["displaced_at_birth"]["edits"], 193)
        self.assertEqual(totals["groups"]["free_only"]["displaced_at_birth"], 4)
        self.assertEqual(sum(r["edits"] for r in totals["groups"].values()), totals["edits"])
        self.assertEqual(result["edge_sha256"], census.build(7000984, 1, limit=0)["edge_sha256"])
